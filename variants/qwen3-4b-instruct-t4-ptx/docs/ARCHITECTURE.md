# Qwen3-4B-Instruct-2507 T4 PTX architecture

## Model

Standard dense Qwen3:

- 36 layers, hidden 2560, MLP 9728, vocab 151936.
- 32 Q heads / 8 KV heads, head_dim 128, GQA 4:1.
- Full RoPE over 128 dims, `rope_theta = 5e6`.
- Standard RMSNorm (`x * rsqrt(mean(x²)+eps) * w`), not zero-centered.
- Tied embedding / LM head.

## Per-layer path

```
h = rmsnorm(x, input_layernorm)
qkv = q8gemv(qkv_w, h)            # [6144, 2560] = q 4096 + k 1024 + v 1024
q = rmsnorm(q, q_norm)            # 32 heads of 128
k = rmsnorm(k, k_norm)            # 8 heads of 128
q, k = rope(q, k, pos)            # full 128-dim NeoX
kv_append(k, v, pos)
attn = attn32(q, k_cache, v_cache, pos+1)   # 32 Q / 8 KV, GQA 4
o = q8gemv(o_w, attn)             # [2560, 4096]
x = x + o
h = rmsnorm(x, post_attention_layernorm)
gu = q8gemv(gate_up_w, h)         # [19456, 2560] = gate + up
mlp = silu_mul(gu)                # 9728
o = q8gemv(down_w, mlp)           # [2560, 9728]
x = x + o
```

Final `rmsnorm`, then tied `lm_head` Q8 GEMV [151936, 2560].

## Kv cache and buffers

- KV cache per layer: `K`, `V` each `float32[max_seq, 8, 128]` (1024 floats).
- `copy2` appends 1024 floats per layer.
- `attn32` uses one block of 1024 threads (32 warps), one Q head per warp,
  GQA group 4, two-pass online softmax.
- RoPE table: `[max_seq, 64]` FP32, full 128-dim split-half.

## Weight cache

- Per-row Q8_0 int8 weights + FP32 scale per 32 values.
- `q/k/v` are concatenated to `[6144, 2560]`; `gate/up` to
  `[19456, 2560]`.
- Norm weights and RoPE tables stay FP32.
- GPU: ~5.1 GB after load.
