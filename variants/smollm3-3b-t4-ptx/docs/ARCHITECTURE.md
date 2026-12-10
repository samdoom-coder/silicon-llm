# SmolLM3-3B T4 PTX architecture

Dense SmolLM3 (HuggingFaceTB/SmolLM3-3B), 36 layers, with hybrid
RoPE/NoPE attention: the base `attn` kernel's hard-coded GQA ratio of 2 and
the 1024-float KV stride of the base `copy2` kernel do not fit, so this
variant adds a generic-group attention kernel and a generic-stride KV
append (see `smollm3_ptx.py`).

## Per-layer path

```
h = rmsnorm(x, input_layernorm)
qkv = q8gemv(qkv_w, h)            # [3072, 2048] = q 2048 + k 512 + v 512
q, k = rope(q, k, pos)            # full 128-dim NeoX, except on NoPE layers
kv_append(k, v, pos)              # copy2g, stride 512 (4 KV heads x 128)
attn = attn_gqa(q, k_cache, v_cache, pos+1)   # 16 Q / 4 KV, GQA 4
o = q8gemv(o_w, attn)             # [2048, 2048]
x, h = add_rmsnorm(x, o, post_attention_layernorm)
gu = q8gemv(gate_up_w, h)         # [22016, 2048] = gate + up
mlp = silu_mul(gu)                # 11008
o = q8gemv(down_w, mlp)           # [2048, 11008]
x, h = add_rmsnorm(x, o, next_input_layernorm)  # or final norm
```

No Q/K-norm and no attention or MLP biases (unlike Qwen3) — the `qkv` GEMV
output goes straight to RoPE (on RoPE layers). Layers whose 1-based index is
a multiple of 4 (index 3, 7, 11, ..., 35; 9 of 36 layers) are NoPE: `rope` is
skipped for both Q and K and positions enter those layers only through the
cached K/V sequence order.

## Buffers

- KV cache per layer: `K`, `V` each `[max_seq, 4, 128]` FP32 (stride 512).
- Activations: x/h 2048, qkv 3072, attn 2048, o 2048, gate_up 22016, mlp 11008.
- RoPE table `[max_seq, 64]` FP32, theta 5e6.
- Logits: tied embedding GEMV `[128256, 2048]`, no separate LM head.

## Weight cache

Per-row Q8_0: int8 weights + FP32 scale per 32 values. `q/k/v` concatenated to
`[3072, 2048]`; `gate/up` concatenated to `[22016, 2048]`.

## Batched prefill

`Engine.prefill(ids)` runs the same per-layer math in chunks of 16 tokens
(token-major activation buffers, final chunk padded with token 0):

```
embed chunk -> xb                       # 16 embed_q8 launches
h = rmsnorm(xb, in_norm, vectors=16)
qkv = q8gemm16(qkv_w, h)                # weights read once per chunk
q, k = ropeb(q, k, pos0, stride=3072)   # skipped on NoPE layers
copy2gb(k, v, stride 3072 -> KV rows of 512)
attn = attn_gqab(pos0, ...)             # token t attends to pos0+t+1 keys
o = q8gemm16(o_w, attn); xb += o        # add_loopb
h = rmsnorm(xb, post_norm, vectors=16)
gu = q8gemm16(gate_up_w, h); mlp = silu_mul(gu, vectors=16)
o = q8gemm16(down_w, mlp); xb += o
```

The last real token's row then goes through the final norm + tied-embedding
GEMV for logits. Padded tail tokens write KV rows past the last real
position (the cache is allocated with 16 slack rows); real tokens never
attend to them (causal `n = pos0 + t + 1`), and decode overwrites those
rows before reading them. Residual adds use `add_loopb` + `rmsnorm` here
rather than the fused `add_rmsnorm` (which is single-vector; the GEMMs
dominate prefill time anyway). Logits are identical to the step loop.

## New kernels (vs the shared `t4ptx.py` base)

| Kernel | What it does |
|---|---|
| `copy2g` | KV append with runtime stride in floats; any `n_kv * head_dim` multiple of 4, not just 1024 |
| `attn_gqa` | Decode attention with runtime GQA group (`kv_head = q_head / group`); one warp per Q head, two-pass online softmax |
| `add_loop` | residual add for arbitrary N |
| `add_rmsnorm` | fused residual add + RMSNorm (x += r; h = rmsnorm(x)·w), as in Qwen3-1.7B |
| `copy2gb` | batched KV append for prefill chunks (runtime src/dst strides) |
| `attn_gqab` | batched GQA attention for prefill (runtime group, causal per token) |
| `add_loopb` | batched residual add over a prefill chunk, any hidden size |

GPU after load: see `benchmarks/smollm3-3b-t4-ptx.md`.
