# Muse Glimmer 1.5 30B INT4 RTX 3090 PTX — Stage 4 benchmark notes

Variant: [`variants/muse-glimmer-1.5-30b-rtx3090-ptx`](../variants/muse-glimmer-1.5-30b-rtx3090-ptx/README.md)
(stage 4: DFlash-2 INT4 assistant drafter + 16-token MMA verify + fused target kernels).

## Environment

RTX 3090 (SM86), 24 GB, driver 535.309.01, CUDA 12.2, **220 W power cap**
(aiccloud container; `nvidia-smi -pl` not permitted). GPU clocks observed
during sustained int8 MMA: ~450-900 MHz at ~219 W; a plain 256 MB copy
kernel sustains 835 GB/s at ~1450 MHz/219 W (SM power throttling is the
limiter, not HBM). Strata's reference `muse-glimmer15-sm86` 249.94 / 317.49
/ 284.00 tok/s rows use CUDA 13 at stock power (~350 W) and ~25 ms/round.

## `validate_stage4.py` (single run, GPU warm after load)

```
GPU: NVIDIA GeForce RTX 3090  max_seq=8192  draft=True
prefill   13 tok mma:    42.5 ms (306.0 tok/s)
prefill   32 tok mma:    47.8 ms (669.9 tok/s)
prefill  128 tok mma:   201.3 ms (635.8 tok/s)
prefill 1024 tok mma:  1842.6 ms (555.7 tok/s)
[correct  ] batch-1  33.9 tok/s vs DFlash  187.4 tok/s | identical prefix 48/48 (first diff None)
[loop_raw  ] p= 14 out= 96  259.3 tok/s | rounds= 9 em/round=10.7 acc=0.64 ms/round= 41.1 total=0.43s
[reason    ] p=112 out=200  285.3 tok/s | rounds=16 em/round=12.5 acc=0.76 ms/round= 43.8 total=0.91s
[cpp_chat  ] p=102 out=160  170.8 tok/s | rounds=22 em/round= 7.3 acc=0.42 ms/round= 42.6 total=1.15s
[cpp_raw   ] p= 19 out=128  204.2 tok/s | rounds=15 em/round= 8.5 acc=0.50 ms/round= 41.8 total=0.68s
[short     ] p= 83 out= 64  152.1 tok/s | rounds=10 em/round= 6.4 acc=0.35 ms/round= 42.1 total=0.58s
[story     ] p= 13 out= 96   42.7 tok/s | rounds=54 em/round= 1.8 acc=0.05 ms/round= 41.7 total=2.31s
```

Long-context checks:
- 716-token prompt (chat retrieval-style): 64 tok, 78.0 tok/s, 3.8 em/round,
  0.18 acceptance, 48.3 ms/round (target attention over 2048 window grows;
  draft ring context 716 rows).
- 2422-token prompt (ring wraps past 2048): runs cleanly, 48 tok, 63.0 tok/s,
  4.0 em/round, 63.5 ms/round.

## Why round time is ~42 ms on this instance (energy wall)

Measured steady phases (all at 220 W cap):
- verify GPU busy ~32.7 ms/call (after fusing/unifying small kernels);
- draft generate 5.7 ms + append ~0.3 ms;
- CPU launch overhead ~10.5 ms is mostly overlapped; queueing 4 verify calls
  back-to-back gives 32.7 ms per call GPU throughput.
Ablation: removing the `mlpg` GEMM drops a verify call 32.9 -> 15.8 ms;
removing o+down splits drops it 10.2 ms; removing all small fused kernels
does not reduce wall time because the freed power lets clocks rise on the
remaining GEMMs (total round is pinned at ~9 J / 220 W). Splitting work into
more blocks, reducing instructions, or using packed weights (q4pk) only
gives 5-15% on isolated high-clock kernels and ~0% steady round time unless
total bytes/energy drop.

The practical consequence: `tok/s ≈ (emitted tokens per round) / 0.042 s`.
DFlash-2 acceptance is high on structured code/reasoning/loop prompts
(acc 0.42-0.76, em/round 7.3-12.5 -> 153-285 tok/s) and low on open-ended
prose (acc 0.05, em/round 1.8 -> 43 tok/s). Raising the power cap to ~350 W
would scale this toward the Strata range (250-300+ tok/s) without code
changes; on the 220 W container we observed up to 285 tok/s on the integer
recurrence prompt and 259 tok/s on the loop prompt.

## Kernel tests

- `test_dflash_kernels.py`: w4a16_mma16_c64/c128, dense_bf16_m16,
  rmsnorm_bf16_rows, embed_raw16, dconv16, draft_qk_rope16, draft_ctx_kv,
  draft_attn16, swiglu16, draft_top16 / split+merge, selector_pairs/choose,
  capture_taps, quant8_rows_bf16, dense_bf16_mma16 (bit mismatch <0.5%),
  q4gemm_mma16_sk_bf16 (exact vs non-split), post_add_pre_quant_part3 (exact).
- `test_fused_target.py`: fused target kernels vs unfused reference (q bytes
  exact; qk norm/rope/attn within 1e-6; attention rel 1e-3 fp32 online
  softmax).
- Existing Stage 0-3 tests all still pass.

## Files

- `dflash_kernels.py`, `dflash.py`
- `prefill_kernels.py`: q4gemm_mma16_c64/c128 (+ bf16/split-K), dense MMA,
  fused target kernels, sk reductions
- `muse_model.py`: DFlash load, tap capture, verify_dflash, greedy_dflash
- `serve_muse.py`, `run_muse.py`: DFlash default in greedy/spec modes
- `test_dflash_kernels.py`, `test_fused_target.py`, `validate_stage4.py`
