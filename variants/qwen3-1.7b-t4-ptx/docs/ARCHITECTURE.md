# Qwen3-1.7B T4 PTX architecture

Standard dense Qwen3, 28 layers.

## Per-layer path

```
h = rmsnorm(x, input_layernorm)
qkv = q8gemv(qkv_w, h)            # [4096, 2048] = q 2048 + k 1024 + v 1024
q = rmsnorm(q, q_norm)            # 16 heads of 128
k = rmsnorm(k, k_norm)            # 8 heads of 128
q, k = rope(q, k, pos)            # full 128-dim NeoX
kv_append(k, v, pos)
attn = attn(q, k_cache, v_cache, pos+1)   # 16 Q / 8 KV, GQA 2
o = q8gemv(o_w, attn)             # [2048, 2048]
x, h = add_rmsnorm(x, o, post_attention_layernorm)
gu = q8gemv(gate_up_w, h)         # [12288, 2048] = gate + up
mlp = silu_mul(gu)                # 6144
o = q8gemv(down_w, mlp)           # [2048, 6144]
x, h = add_rmsnorm(x, o, next_input_layernorm)  # or final norm
```

The fused `add_rmsnorm` writes both the updated residual `x` and the next
normalized `h`, removing one kernel launch and one pass over `x` per residual.

## Buffers

- KV cache per layer: `K`, `V` each `[max_seq, 8, 128]` FP32.
- Activations: x/h 2048, qkv 4096, attn 2048, o 2048, gate_up 12288, mlp 6144.
- RoPE table `[max_seq, 64]` FP32, theta 1e6.

## Weight cache

Per-row Q8_0: int8 weights + FP32 scale per 32 values. `q/k/v` concatenated to
`[4096, 2048]`; `gate/up` concatenated to `[12288, 2048]`.

GPU after load: ~2.43 GB.
