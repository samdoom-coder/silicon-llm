# Architecture

## Q8_0 layout

Every 2D weight is stored as:

```
q:     int8[M, K]          row-major, K a multiple of 32
scale: float32[M, K/32]    one scale per 32-element block
```

The GEMV/GEMM kernels read one 4-byte group of `q` and one FP32 `scale` per
lane per 128-element chunk. The host concatenates:

- `q_proj [2048,1024] + k_proj [1024,1024] + v_proj [1024,1024]` into
  `qkv [4096,1024]`
- `gate_proj [3072,1024] + up_proj [3072,1024]` into `gate_up [6144,1024]`

so a decoder layer is four weight streams: QKV, O, gate/up, down.

## Buffers

Activations are FP32. For the single-token decode path:

| Buffer | Elements |
|---|---:|
| `x` | 1024 |
| `h` | 1024 |
| `qkv` | 4096 |
| `attn` | 2048 |
| `o` | 1024 |
| `gate_up` | 6144 |
| `mlp` | 3072 |
| `logits` | 151936 |

The batched prefill path has the same buffers with a leading 16-token
dimension (`xb`, `hb`, `qkvb`, `attnb`, `ob`, `gub`, `mlpb`).

KV cache per layer: `K` and `V`, each `float32[max_seq, 8, 128]`.
RoPE: `cos` and `sin`, each `float32[max_seq, 64]`, NeoX split-half
(`rotate_half` with `rope_theta = 1e6`).

## Decode path

For each generated token:

1. `embed_q8`: dequantize the token row from the Q8 embedding table.
2. For each of 28 layers:
   - `rmsnorm` on `x` -> `h`
   - `q8gemv` QKV [4096,1024] -> `qkv`
   - `rmsnorm_heads` Q (16 heads) and K (8 heads)
   - `rope` at the current position
   - `copy2` K/V into the cache
   - `attn`: 16 warps, one per Q head, two-pass online softmax, warp shuffles
   - `q8gemv` O [1024,2048] -> `o`
   - `addf` residual
   - `rmsnorm` on `x` -> `h`
   - `q8gemv` gate/up [6144,1024] -> `gu`
   - `silu_mul` -> `mlp [3072]`
   - `q8gemv` down [1024,3072] -> `o`
   - `addf` residual
3. Final `rmsnorm`, tied `lm_head` Q8 GEMV [151936,1024] -> logits.
4. `argmax` (greedy) or host sampling.

## Batched prefill

Prompt tokens are processed in chunks of 16:

- `q8gemm16` computes QKV / O / gate-up / down for all 16 tokens, reading each
  weight block once.
- `rmsnorm`, `rmsnorm_heads`, `ropeb`, `copy2b`, `attnb`, `addf`, `silu_mul`
  carry a vector/token dimension.
- Attention still runs per token (`attnb`, one CTA per token) with
  `n = position + 1`; future K/V entries in the chunk are written but ignored.
- The last chunk is padded to 16; logits come from the last real token.

## Cubin

`build_cubin.sh` writes `qwen06.ptx`, then:

```sh
ptxas -arch=sm_75 qwen06.ptx -o qwen06_sm75.cubin
```

`qwen06_sm75.cubin` has one `.text.<kernel>` section per entry. The Python host
loads the whole module and resolves functions by name. The zero-CUDA NVRM path
would map those sections directly; see `NVRM_SM75_SCOPE.md`.
