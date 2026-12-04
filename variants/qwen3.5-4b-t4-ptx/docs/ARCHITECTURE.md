# Qwen3.5-4B T4 PTX architecture

## Text decoder

The checkpoint is `Qwen3_5ForConditionalGeneration`. Only
`model.language_model` is loaded; `model.visual` and `mtp` are ignored.

- 32 decoder layers: `linear_attention` ×3, `full_attention` ×1, repeated 8×.
- Hidden 2560, MLP 9216, vocab 248320.
- The embedding and LM head are tied.

## Norms

- `input_layernorm`, `post_attention_layernorm`, `norm`:
  `y = x * rsqrt(mean(x²)+eps) * (1 + w)` (`rmsnorm_zc`).
- Full-attention `q_norm`/`k_norm`: same zero-centered RMSNorm over 256.
- Linear-attention `norm`: `y = rmsnorm(x) * w * silu(z)` (`rmsnorm_gated`),
  one 128-dim vector per value head.

## Full attention layers (indices 3, 7, …, 31)

```
q, gate = q_proj(x).view(16, 2, 256).unbind(2)
q = q_norm(q); k = k_norm(k)
q, k = partial_rope(q, k, first 64 dims)
attn = softmax(q kᵀ / 16) v
out = o_proj(attn * sigmoid(gate))
```

The host reorders `q_proj` rows to `[all Q heads][all gate heads]` before Q8
quantization, so the kernel can split the output at 4096 elements.

KV cache: `[max_seq, 4, 256]` FP32 per layer.

## Linear attention layers (24 layers)

```
qkv = in_proj_qkv(x)                    # 8192 = q(16*128) + k(16*128) + v(32*128)
qkv = silu(conv1d(qkv, kernel=4))
z   = in_proj_z(x)                      # 32*128
a   = in_proj_a(x)                      # 32
b   = in_proj_b(x)                      # 32
q,k = l2norm(q), l2norm(k); q *= 1/sqrt(128)
g   = -exp(A_log) * softplus(a + dt_bias)
beta= sigmoid(b)
state[vh] = state[vh] * exp(g)
kv_mem[v] = Σ_k state[vh,k,v] * k[k]
delta[v]  = (v[v] - kv_mem[v]) * beta
state[vh,k,v] += k[k] * delta[v]
out[v] = Σ_k state[vh,k,v] * q[k]
out = out_proj(gated_rmsnorm(out, z))
```

The recurrent state is `[32, 128, 128]` FP32 per layer (2 MB), kept across
tokens. The conv history is 3 tokens × 8192 channels per layer.

## Weight cache and memory

- Q8_0 cache: per-row int8 + one FP32 scale per 32 weights.
- `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate/up`, `down`, and projections
  are Q8 GEMV matrices.
- `A_log`, `dt_bias`, `conv1d.weight`, and all norm weights stay FP32.
- GPU: ~5.0 GB after load (Q8 weights + KV cache + DeltaNet states).

## Kernel launch order (per layer)

- Linear: RMSNorm, qkv/z/a/b GEMV, conv1d, L2norm q/k, gate, DeltaNet,
  gated norm, out_proj, residual, post-norm, gate/up, SiLU, down, residual.
- Full: RMSNorm, q/k/v GEMV, q/k norm, partial RoPE, KV append, attention,
  output gate, o_proj, residual, post-norm, gate/up, SiLU, down, residual.

All GPU compute is in `qwen35_ptx.py`; the host is Python.
