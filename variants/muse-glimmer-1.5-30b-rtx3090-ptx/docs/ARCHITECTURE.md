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


---

# Stage 1 — text-only engine implementation notes

## Forward pass and kernel schedule (per token, per layer)

```
x = embed_norm(embed_q4[token])                    plain RMSNorm (no scale, eps 1e-5)
for each of 52 layers:
  rmsnorm_w_quant(x, in_norm, h) -> h_q8          fused centered norm (1+w, eps 1e-5) + INT8 quant
  qkvg = q4gemv_v2(q|k|v|gate rows, h_q8)         one 8704-row GEMV -> q[4096] k[256] v[256] gate[4096]
  qknorm(q, k): q *= 3.87, k *= 1                 per-head no-scale RMSNorm(eps 1e-5), head_dim 128
  rope_hs(q, k, pos)                              sliding layers only; rotate_half with theta 5e5
  kv_copy(k, v -> cache)                          ring slot pos%2048 (SWA) or linear slot pos (global)
  attn(q, kc, vc, n, 32Q/2KV, 1/sqrt(128))        online-softmax GQA, fp32
  sigmoid_mul_quant8(attn, gate) -> a_q8          attn * sigmoid(gate), fused INT8 quant
  o = q4gemv_v2(o_proj, a_q8)
  post_add_pre(o, post_attn_norm, x, pre_ffn_norm, h)   x += rmsnorm(o, 1e-8)*(1+w); h = rmsnorm(x,1e-5)*(1+w)
  quant8(h) -> h_q8
  gu = q4gemv_v2(mlp gate|up rows, h_q8)          one 39936-row GEMV
  silu_mul_quant8(gu_gate, gu_up) -> m_q8         silu(gate)*up, fused INT8 quant
  o = q4gemv_v2(mlp_down, m_q8)
  post_norm_add(o, post_ffn_norm, x)              x += rmsnorm(o, 1e-8)*(1+w)
x = rmsnorm_w(x, final_norm, 1e-5) ; quant8(x) ; logits = q4gemv_v2(lm_head, x_q8)
greedy: argmax_softcap_part (64 blocks) + argmax_softcap_final -> 4-byte readback
```

Total: 52 layers × ~14 kernel launches + final ≈ 720 launches/token (down from
1083 in the first working version). All GEMV weights are concatenated at load:
`q|k|v|attn_gate` [8704, 6656] and `mlp gate|up` [39936, 6656].

## Why `q4gemv_v2` matters under the power cap

The container enforces 220 W (default 350 W). During a mixed 52-layer loop the
SM clock settles at ~0.7–1.1 GHz, so the dequant/dp4a/shuffle instruction count
of the GEMV matters, not just bandwidth. v1 did a 5-shuffle warp reduction for
every 256-weight group. v2 keeps a per-lane fp32 accumulator
`acc += float(dot_lane) * scale_g` (scale is uniform across lanes in a group)
and a lane-0 accumulator for the `scale_g * offset_g * xsum_g` term, then does
**one** warp reduction per row. Measured on 39936×6656: 0.201 → 0.161 ms
(unthrottled) and **0.399 → 0.222 ms** after sustained load (throttled).

Other measured pieces (short context): GEMV per layer ≈ qkvg 0.06 ms + o ~0.04
ms + mlpg 0.22 ms + down ~0.13 ms (throttled); ~10 small kernels ≈ 4–5 ms/token;
attention ≈ 0.04 ms/layer at n=60. Token time ≈ 29.4 ms → 34 tok/s.

Attention scaling (single block per head, fp32 KV): n=64 0.05 ms, n=256 0.17
ms, n=1024 0.64 ms, n=2048 1.27 ms, n=4096 3.40 ms per layer — this is the next
bottleneck for long context, addressed in Stage 2 by parallel/flash-style
attention (and optionally INT4 global KV per the spec).

## Memory layout

* Weights: 14.36 GB canonical fractional_q4 (13.67 GB GEMV modules + 0.69 GB
  embedding table); 0.2 MB norms (bf16 loaded → fp32; centered norms get
  `1 + w` folded at load).
* KV cache: fp32, 39 SWA layers × 2048 slots × 256 floats × 2 (K,V) = 156 MB +
  13 global layers × max_seq × 256 × 2 × 4 B (0.87 GB at max_seq=32768).
* Engine buffers < 5 MB (logits 808 KB, xq 19.5 KB, etc.).
* Measured VRAM: 14.1 GiB used at max_seq=4096; 15.2 GiB at max_seq=32768
  (24 GB card leaves ~9 GB free).

## Stage 2+ roadmap (updated)

- [ ] Stage 2: batched INT8 `mma.sync.aligned.m16n8k32` GEMM prefill (current
      prefill is the same batch-1 kernels as decode, 33–36 tok/s).
- [ ] Attention: parallel over context (split-K/flash style), share KV loads
      across the 16 GQA query heads, optional INT4 global KV (group 32) and
      fp16 SWA; target < 0.2 ms/layer at 2K and usable 32K context.
- [ ] Remove remaining per-layer launches: fuse `post_add_pre` + `quant8`,
      `post_norm_add` + next `rmsnorm_w_quant`, qknorm + rope (≈650 → ≈450).
- [ ] Stage 3/4: DFlash-2 drafter integration (speculative decode; the biggest
      end-to-end speed lever — llama.cpp currently gets 2.2×–4× from it) and
      the ViT-G/14 vision encoder.
- [ ] Optional HTTP server reusing the same template/tool format as llama.cpp.


---

# Stage 2 — batched prefill implementation notes

## Chunked forward (`Engine.prefill`, chunk=128, tb=8)

Workspace (zeroed once with `cuMemsetD8`): x/h [128, 6656] fp32, qkvg
[128, 8704] fp32, attn/gated [128, 4096], o [128, 6656], gu [128, 39936],
mlp [128, 19968], xq2 [128, 19968] int8 (permuted), xs [128, 78] int32, xsc
[128] fp32, tok [128] u32 — ~53 MB. T is padded to `Tpad = ceil(T/tb)*tb`
with token 0 (padded rows never affect real rows in norms/GEMMs; attention
processes only real T tokens).

Per layer:
```
rmsnorm_w_quant_rows(x -> htmp, xq2, xs, xsc)         [Tpad]
q4gemm_t8(qkvg -> Q|K|V|gate)                          [Tpad]
qknorm_rows(Q, K) ; rope_rows(Q, K) if local
kv_copy_rows(K, V -> linear caches at pos0..pos0+T-1)  [T real]
attn_warp_prefill(Q -> attn)                           [T real]
sigmoid_mul_strided(attn, gate -> gated)               [Tpad]
quant8_rows_perm(gated -> xq2,xs,xsc)                  [Tpad]
q4gemm_t8(o_proj -> o) ; post_add_pre_rows(o, x -> x, h)
quant8_rows_perm(h) ; q4gemm_t8(mlp gate|up -> gu)
silu_mul_split(gu -> mlp) ; quant8_rows_perm(mlp)
q4gemm_t8(mlp_down -> o) ; post_norm_add_rows(o, x)
```
Then final weighted RMSNorm + `quant8` + `q4gemv_v2(lm_head)` on the last
real row only.

## Attention rewrite

Old `attn_prefill`: grid 32 (query heads), each block walked T queries × n
tokens serially with two `bar.sync` per KV token — only 32 blocks on 82 SMs
and latency-bound (36–60 ms/layer at pos0 512–900 for T=128).

New `attn_warp_prefill`: one warp per (query token, query head); block = 4
warps (4 consecutive queries), grid = `(ceil(T/4), 32)`. Each lane owns 4
head-dim elements, loads K/V with `ld.global.v4.f32`, reduces the 128-wide
dot with 5 `shfl.sync.down` + one `shfl.idx` broadcast (no shared memory,
no barriers). Online softmax state (m, l) and 4 accumulators are per-lane
registers. Thousands of independent warps hide L2 latency: 0.09 ms/layer at
pos0=0, 0.65 ms at pos0=512, 1.08 ms at pos0=900 (T=128).

The decode path now calls the same kernel with T=1 and block=32
(`attn_warp_decode`), guaranteeing bit-identical numerics between prefill
and batch-1 (verified: rel diff 0.0) and speeding up long-context decode
(0.038 ms/layer at n=61, 0.258 at n=513, 1.00 at n=2048).

## `q4gemm_gs256_t8/t16` notes

- Grid `(ceil(M/8), Tpad/tb)`, block 256 (8 warps); warp = one output row
  for `tb` tokens. Per 256-weight group: one u32 weight load (8 nibbles),
  `and`/`shr` split to even/odd int8 words, one fp16 scale load, then for
  each token: one `ld.global.v2.u32` of permuted activations + two
  `dp4a.s32.s32` into a per-lane fp32 accumulator `acc += dot*scale`.
  Offset term `scale*offset*xsum` is accumulated by lanes `lane < tb`
  (each lane handles one token's xsum stream) and folded in at the end via
  `shfl.idx`; one 5-step warp reduction per (token, row).
- `tb=8` beats `tb=16` on this card (21.6 vs 31.7 ms/layer for T=128):
  fewer registers → higher occupancy; tb=8 still amortizes each weight load
  across 8 tokens (weights 13.67 GB × 16 token-tiles per 128 tokens).
- Achieved ~6.4 TFLOP/s effective under the 220 W cap; INT8 tensor-core
  `mma.sync.aligned.m16n8k32` is the next big prefill step (~2–3×).

## Stage 2 validation summary

- `test_prefill_kernels.py`: all 13 Stage 2 kernels vs float64 NumPy refs,
  rel err 7e-8…2e-7 (attn_prefill/attn_warp standalone vs reference 4e-7;
  q4gemm t8/t16 7e-8…1.5e-7 using the kernel's quantized activations).
- `validate_stage2.py`: prefill vs batch-1 logits = 0.0 rel diff, top-1
  identical; vs llama.cpp greedy: p1 48/48, p4 48/48, p2 2/48, p3 8/48.
- Prefill 1024 tok: 110.2 tok/s (tb=8), 77.5 tok/s (tb=16).
- `max_seq=32768` (linear KV for all 52 layers): 17.5 GiB VRAM used.

## Remaining roadmap (Stage 2 snapshot — superseded by Stage 3/4 notes below)

- [x] INT8 tensor-core GEMM prefill (`mma.sync.m16n8k32`), target 300+ tok/s
      → Stage 3: 556 tok/s at 1024 tokens
- [x] Flash-style split-context attention for very long prompts; INT4 global KV
      → split-K attention added (8 splits/head); fp16/int8 KV still future work
- [x] DFlash-2 drafter / speculative decoding → Stage 4 (block-16, 16-token verify)
- [x] HTTP server → Stage 3/4 (`serve_muse.py`); vision encoder still out of scope

See [`FUTURE_WORK.md`](FUTURE_WORK.md) for the Stage 5+ prioritized roadmap
(long-context attention/KV cache, prefill, draft acceptance, serving).


---

# Stage 3 — tensor-core prefill + speculative verify notes

## MMA fragment layout (validated against NumPy, exact)

`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with lane `l`,
`g = l >> 2`, `t = l & 3`:
- A (16 tokens × 32 k, row-major int8): `a0` row g cols 4t..4t+3; `a1` row g+8
  cols 4t..; `a2` row g cols 16+4t..; `a3` row g+8 cols 16+4t..
- B (32 k × 8 cols, col-major int8 = 8 weight rows of 32 codes): `b0` outcol g,
  k 4t..4t+3; `b1` outcol g, k 16+4t..
- C (16×8 int32): `c0,c1` row g cols 2t,2t+1; `c2,c3` row g+8 cols 2t,2t+1.
Nibble unpack of 4 codes from a packed u16 `w`: `lo = w & 0x0F0F`, `hi =
(w >> 4) & 0x0F0F`, `prmt(lo, hi, 0x5140)` → four int8 codes in one u32.

## `q4gemm_mma32` tiling

- Grid `(ceil(M/32), Tpad/32)`, block 128 (4 warps). Block tile = 32 tokens ×
  32 output cols.
- Shared per 256-group: A 32 rows × 256 B at stride **272 B** (16-byte aligned;
  bank shift 4 per row → 8 rows × 4 t-lanes map to 32 distinct banks), packed B
  32 cols × 128 B at stride **144 B**. Copies are 512 + 256 16-byte vector
  loads per block (128 threads × 4 + × 2).
- Each warp owns out cols `n0 = blockIdx.x*32 + warp*8` and computes both
  16-token halves: 4 mma per two k-steps? per k-step: 8 A shared u32 loads,
  2 B shared u16 loads + 2 unpacks, 2 mma (two token tiles sharing B).
- Group epilogue: C int32 → fp32; `acc += dot*scale + (scale*offset)*xsum`
  using per-lane col scales/offsets and row xsums; fp32 acc over 4 rows/lane.
- 72 regs, 12.5 KB smem, no spills. 1.16 ms for 39936×6656×128 (8.2× dp4a,
  6.4 ms → matches cuBLAS BF16 at 1.17 ms; raw mma peak measured 122.5 TMAC/s).

## Verify and suffix drafter

- `Engine._forward_batch(ids, pos0, mma)` extracted from `_prefill_chunk`;
  `verify_batch` tails it with `rmsnorm_w_rows` + `quant8_rows` (canonical
  layout) + `q4gemm_mma32(lm_head)` into a 32×202048 fp32 logits buffer and
  `argmax_softcap_rows` (one 256-thread block per row, 20 µs-class).
- `greedy_spec`: maintains KV validity through `q_last`; each round verifies
  `[tok] + draft` at `q_last+1`, accepts the matching prefix `m`, emits
  `tok + draft[:m] + correction`, sets `q_last += 1+m`. Suffix drafter uses
  latest-position tables for 2/3/4-gram contexts (history incl. prompt);
  after two consecutive zero-accept rounds it skips drafting for 8 tokens
  (batch-1 path). `verify_batch` writes KV for the whole block; rejected slots
  are simply overwritten next round.
- Round cost measured ~40–50 ms at short context for Tpad=32 (52 MMA layers
  ~26 ms, attention ~2 ms, row kernels/launch overhead the rest) — trimming the
  duplicated `rmsnorm_w_quant_rows`+`quant8_rows` pair and fusing tails is the
  next easy win before the DFlash-2 drafter port.

## Next: DFlash-2 assistant (Stage 3b)

Checkpoint `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`: 5-layer W4A16
(Qwen3-style INT4 gs=256, BF16 activations) 2.8B drafter, hidden 6656, 32Q/8KV,
sliding window 2048, block_size 16, mask token 201818, taps at target layers
[1,13,25,37,49], conv kernel 2 / groups 16, selector rank 256 top_k 16,
1.75 GB safetensors. Needs: 5-layer forward (reuse q4gemv/MMA, BF16 path or
dequant to fp32), conv/feature projection, candidate selector, tap gathering
from target layer outputs (pf hidden states at 5 layers), block-16 masked
drafting, and mapping its sampled block into `verify_batch`. Target ~7–8
accepted tokens per ~30–40 ms round → 200–300 tok/s.


---

# Stage 4 — DFlash-2 assistant notes

## Draft model forward (validated against a PyTorch CPU reference)

- Reference: `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, config
  `DFlash2DraftModel`, 5 causal-free layers, SWA-2048 all layers,
  `block_size=16`, mask id 201818, taps at target post-FFN residuals of
  layers `[1,13,25,37,49]`, conv kernel 2 / groups 16, selector rank 256
  top_k 16, `fc [6656, 33280]` q4, per-layer q/k/v/o/gate/up/down q4
  (`q,k,v` concatenated to `[6144,6656]`, `k+v` to `[2048,6656]`,
  `gate+up` to `[39936,6656]`), 45 BF16 tensors.
- Tap layout: `[row][tap][6656]` BF16 (`capture_taps` converts target FP32
  residuals after layers 1/13/25/37/49 during prefill/verify). Context
  `fc -> hidden_norm` gives `[row, 6656]`; each layer projects context K/V
  (k_norm + RoPE at absolute committed position) into a BF16 ring
  `[2048][8][128]` per layer and V ring; `draft_ctx_kv` writes only rows
  `< count` (16-row chunks).
- Noise block: ids `[anchor, 201818 x15]` -> raw target q4 embedding (no
  norm) -> per layer: input RMSNorm -> conv kernel projection (dense BF16
  `dm_32_256`) -> grouped dynamic causal 2-tap conv (`dconv16` side 0) ->
  qkv W4A8 (`q4gemm_mma16_bf16` / split-K) -> Q/K RMSNorm + RoPE (`cos/sin`
  tables shared with target, pairs t,t+64) -> attention over ring context
  window `[max(0,pos+r-2047), pos-1]` plus all 16 noise rows bidirectional
  (`draft_attn16`, 1 warp per (row,head), online softmax) -> o W4A8 ->
  conv side 1 + residual -> post_attn RMSNorm -> conv projection/conv ->
  gate+up W4A8 -> SwiGLU BF16 -> down W4A8 -> conv side 1 + residual.
  Final RMSNorm -> target lm_head q4 raw logits (no multiplier/softcap) ->
  top-16 per block row 1..15 -> selector projection/pairs/choose.
- Reference comparison on the prompt "The capital of France is" with six
  prompt taps: context K/V matched to 1e-3 relative (BF16 rounding of the
  different fp32 accumulation order), final draft norm matched to ~1%
  relative norm, and proposals matched exactly for the tested block. Draft
  kernels `test_dflash_kernels.py` match their float/BF16 NumPy references.

## Target verify 16-token path

- `q4gemm_mma16_c128`: 8 warps, tile = 16 tokens x 128 output cols (2 N8
  tiles/warp), shared A (16x256 int8, stride 272) + shared B (128x128 B,
  stride 144), 86 regs, 22.8 KB smem. 16-token verify gate: 0.07/0.04/
  0.20/0.15 ms for qkvg/o/mlpg/down at boost clocks (52-layer GEMM sum
  ~26 ms vs ~23 ms DRAM floor); `q4gemm_mma16_bf16_c128` adds BF16 output
  for draft A8 linears.
- Split-K variants (`q4gemm_mma16_sk[64/128]` + `gemm_split_reduce[_bf16]`)
  write raw fp32 partials `[(split*16+row)*N+col]` and reduce * xsc -> fp32
  or BF16. Unit tests: nsplit=1 bit-exact vs non-split; nsplit 2/3 rel err
  ~4e-7. Under the sustained 220 W cap split-K is roughly neutral for the
  target verify (occupancy was already sufficient) but helps the draft A8
  linears (e.g. down 0.24 -> 0.11 ms in the kernel bench).
- Fused small kernels (all bit-exact vs unfused reference):
  `rmsnorm_w_quant_rows_canon` (15 us vs 28 us pair),
  `qknorm_rope_kv_rows` (24 us vs 41 us 3 kernels),
  `sigmoid_mul_quant_strided` (14 us vs 25 us),
  `post_add_pre_quant_rows` (19.5 us vs 28 us),
  `post_add_pre_quant_part3` (reduce + residual + next-layer norm/quant),
  `silu_mul_quant_split` at 1024 threads/row (15 us vs 24 us pair).
- `_forward_batch` MMA loop restructured: first layer input norm+quant
  before loop; each layer's post-FFN residual + next input norm+quant fused
  through `post_add_pre_quant_part3` (verify) or `post_add_pre_quant_rows`
  (prefill); final layer uses `post_norm_add_rows`; taps captured after the
  residual update.

## Power cap finding

The aiccloud RTX 3090 container enforces a 220 W power limit (nvidia-smi
`power.limit 220.00 W`, `clocks_throttle_reasons.active = 0x4` SW Power Cap).
Under sustained int8 MMA (even a single packed-weight GEMM on lm_head), SM
clock settles around 450-900 MHz at ~219 W; a plain memcpy kernel reaches
835 GB/s at ~1450 MHz/219 W. Because the full round (draft + 16-token target
verify) reads ~15.6 GB of weights, time is close to an energy wall:
`verify ~32 ms GPU + draft ~6 ms` ≈ 42 ms/round. Every fusion above improved
isolated high-clock timings but left steady 220 W round time near 42 ms.
With em/round ~8-12.5 this gives 150-285 tok/s depending on prompt
acceptance. Strata's reported 250-317 tok/s / ~25 ms round on one 3090 was
measured with CUDA 13 at stock power (~350 W); energy per round is similar.
To reach 250-300 tok/s consistently on this workload, raise the instance
power limit or use a higher-TDP GPU / multi-GPU split.


## Stage 4 operational entrypoints (fresh machine / no context)

- `requirements.txt`: `numpy`, `tokenizers`, `huggingface_hub` (no torch, no
  safetensors package — target shards and assistant are read by a raw numpy
  safetensors parser; BF16 handled by uint16 -> uint32 shift).
- `scripts/download_model.sh`: downloads target shards 1–3 of 4 (shard 4 is
  vision-only) + tokenizer/config/index to `/root/muse-int4` and the DFlash-2
  assistant to `/root/muse-int4-assistant` via `huggingface_hub.hf_hub_download`.
- `scripts/serve.sh`: restarts `serve_muse.py` detached (`setsid nohup`,
  log `/tmp/muse_server.log`), waits for `/health`, prints the tunnel command.
- `test_loader_offline.py`: CPU-only synthetic-checkpoint test of the raw
  safetensors reader and `Engine._load_weights` (packed/fp16/BF16/concatenation).
- Runtime env vars: `MUSE_INT4_DIR`, `MUSE_ASSISTANT_DIR`,
  `MUSE_DFLASH_A16=1` (force W4A16 draft linears), `MUSE_INT4_CUBIN`.
