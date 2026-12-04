# Qwen3-8B GGUF T4 PTX architecture

## Model

Standard dense Qwen3-8B, text-only:

- 36 layers, hidden 4096, MLP 12288, vocab 151936.
- 32 Q / 8 KV, head_dim 128, GQA 4:1.
- Full RoPE over 128 dims, `theta = 1e6`.
- Standard RMSNorm, **untied LM head** (`output.weight`).

## GGUF Q8_0 repack

GGUF Q8_0 block: 2-byte FP16 scale + 32 int8 = 34 bytes.

Repacked per row into:

```
q:     int8[M, K]
scale: float32[M, K/32]
```

No dequantization to FP32 is done; the original int8 values are preserved and
the FP16 scale is widened to FP32.

GGUF names used:

- `token_embd.weight`, `output.weight`, `output_norm.weight`
- `blk.i.attn_norm.weight`, `blk.i.ffn_norm.weight`
- `blk.i.attn_q.weight`, `attn_k.weight`, `attn_v.weight`, `attn_output.weight`
- `blk.i.attn_q_norm.weight`, `attn_k_norm.weight`
- `blk.i.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight`

`q/k/v` are concatenated to `[6144, 4096]`; `gate/up` to `[24576, 4096]`.

## Per-layer path

```
h = rmsnorm(x, attn_norm)
qkv = q8gemv(qkv_w, h)
q/k norm, full RoPE, KV append
attn = attn32(q, k_cache, v_cache, pos+1)
o = q8gemv(attn_output_w, attn)
x += o
h = rmsnorm(x, ffn_norm)
gu = q8gemv(gate_up_w, h)
mlp = silu_mul(gu)
o = q8gemv(down_w, mlp)
x += o
```

Final norm, then untied `output.weight` Q8 GEMV.

## Memory

- Q8 weights: ~8.5 GB (embedding + untied output + 36 layers).
- KV cache: `[max_seq, 8, 128]` FP32 per layer, ~604 MB at 2048.
- GPU total: ~9.5 GB.
- Repack cache: ~14 GB on disk because per-component and concatenated views are
  both cached; this is a packaging/IO tradeoff, not GPU memory.
