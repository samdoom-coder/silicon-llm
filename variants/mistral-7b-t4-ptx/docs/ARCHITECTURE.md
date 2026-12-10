# Mistral-7B T4 PTX architecture

Standard dense Mistral (Mistral-7B-Instruct-v0.3), 32 layers. First
non-Qwen/SmolLM3 family at 7B scale in this repo; GQA 32Q/8KV at hidden
4096 needs the runtime-group attention kernel and the generic-stride KV
append first written for SmolLM3-3B (see `mistral_ptx.py`).

## Per-layer path

```
h = rmsnorm(x, input_layernorm)
qkv = q8gemv(qkv_w, h)            # [6144, 4096] = q 4096 + k 1024 + v 1024
q, k = rope(q, k, pos)            # full 128-dim NeoX, theta 1e6
kv_append(k, v, pos)              # copy2g, stride 1024 (8 KV heads x 128)
attn = attn_gqa(q, k_cache, v_cache, pos+1)   # 32 Q / 8 KV, GQA 4
o = q8gemv(o_w, attn)             # [4096, 4096]
x, h = add_rmsnorm(x, o, post_attention_layernorm)
gu = q8gemv(gate_up_w, h)         # [28672, 4096] = gate + up
mlp = silu_mul(gu)                # 14336
o = q8gemv(down_w, mlp)           # [4096, 14336]
x, h = add_rmsnorm(x, o, next_input_layernorm)  # or final norm
logits = q8gemv(lm_head_w, h)     # untied LM head [32768, 4096]
```

No Q/K-norm and no attention or MLP biases. Embeddings are untied
(`lm_head.weight` is a separate Q8 matrix), unlike the Qwen3/SmolLM3
variants. RMSNorm eps is 1e-5.

## Batched prefill

`Engine.prefill(ids, pos0=0)` runs the same per-layer math in chunks of
16 tokens (token-major activation buffers, final chunk padded with
token 0) using `q8gemm16` + `ropeb` + `copy2g(1024)`-batched
(`copy2gb`) + `attn_gqab` (causal per token) + `add_loopb`. With
`pos0 > 0` it continues an existing KV cache, prefilling only the new
suffix tokens — the web UI uses this for incremental multi-turn
conversation. Logits are identical to the step loop.

## Buffers

- KV cache per layer: `K`, `V` each `[max_seq (+16 slack), 8, 128]` FP32
  (stride 1024).
- Activations: x/h 4096, qkv 6144, attn 4096, o 4096, gate_up 28672, mlp 14336.
- RoPE table `[max_seq, 64]` FP32, theta 1e6.
- Logits: untied LM head GEMV `[32768, 4096]`.

## Weight cache

Per-row Q8_0: int8 weights + FP32 scale per 32 values. `q/k/v` concatenated to
`[6144, 4096]`; `gate/up` concatenated to `[28672, 4096]`; embed and
lm_head quantized separately.

## Kernels (vs the shared `t4ptx.py` base)

| Kernel | What it does |
|---|---|
| `attn_gqa` | Decode attention, runtime GQA group (32 Q heads = 1024 threads here) |
| `attn_gqab` | Batched version for prefill chunks (causal per token) |
| `copy2g` / `copy2gb` | KV append, single-token and batched runtime-stride forms |
| `add_loop` / `add_loopb` | Residual add, single-vector and batched forms |
| `add_rmsnorm` | Fused residual add + RMSNorm (decode path) |

GPU after load: see `benchmarks/mistral-7b-t4-ptx.md`.
