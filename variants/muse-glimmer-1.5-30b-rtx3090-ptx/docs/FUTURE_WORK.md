# Muse Glimmer 1.5 30B (RTX 3090) — Future work / next steps (Stage 5+)

This file is the hand-off for the next session: what is done, where the
current bottlenecks are, and the ordered list of improvements with expected
gains, effort, files to touch, and acceptance checks. Everything runs on the
same self-contained PTX engine (no PyTorch/cuBLAS/llama.cpp in the hot path).

## Stage 4 baseline (single RTX 3090, 220 W power cap, driver 535 / CUDA 12.2)

| Workload | Stage 4 result |
|---|---:|
| Prefill 1024 tok (MMA) | 556 tok/s (1.84 s); 128 tok 636 tok/s; 13 tok 42.5 ms |
| Reasoning recurrence prompt (chat) | 285 tok/s (`validate_stage4.py`); 331–334 tok/s via server (90% acc, 14.5 tok/round) |
| Repetitive loop prompt (raw) | 259–287 tok/s (64% acc, 10.7 tok/round) |
| C++ chat / raw C++ / short factual chat | 171 / 204 / 152 tok/s |
| Open-ended story (prose) | 43 tok/s (~5% acc, 1.8 tok/round) |
| Long context 230 tok prompt | 84.9 tok/s, 3.8 em/round, 0.18 acc, 44.4 ms/round |
| Long context 716 tok prompt | 78.0 tok/s, 3.8 em/round, 0.18 acc, 48.3 ms/round |
| Long context 2422 tok prompt | 63.0 tok/s, 4.0 em/round, 0.19 acc, 63.5 ms/round |
| Batch-1 greedy (no draft) | 34 tok/s |
| VRAM at `--max-seq 8192` + DFlash | ~16.5 GB used, ~7.3 GB free |

Key constraints discovered:

- **220 W energy wall**: a draft+verify round reads ~15.6 GB of weights and
  costs ~9 J (~42 ms at 220 W) regardless of micro-fusions; SM clock falls to
  ~450–900 MHz under sustained INT8 MMA. `tok/s ≈ tokens_per_round / 0.042`.
- **DFlash-2 sliding window is 2048**: the assistant only sees the last 2048
  target taps; for prompts >2048 the drafter loses older context (architecture
  limit, not a cache bug).
- **Acceptance dominates** normal chat/prose; structured code/reasoning has
  42–90% acceptance.

## Priority 0 — Long-context decode (target: 716 tok ~95–110 tok/s, 2422 tok ~80–100+ tok/s)

Estimated ~8–12 h total on a live GPU (the clearest, largest win).

1. **Shared-KV / flash-style target verify attention (T ≤ 16)** — est. 3–5 h.
   - Why: verify attention currently scans KV per query row/head (split-K 8
     warps/head); KV traffic grows linearly with context and dominates the
     extra 6–21 ms/round at 716–2422 tokens.
   - Do: tile 16 query rows per head and reuse each KV head across its GQA
     query heads (32 Q / 2 KV target); stream K/V tiles through shared memory
     with online softmax; fp32 first, then combine with step 3.
   - Files: `prefill_kernels.py` (`attn_split`, `attn_split_merge`,
     `attn_warp_prefill`), `kernels.py`, `muse_model.py` (`_forward_batch`
     verify path); tests `test_splitk_attn.py`, `test_fused_target.py`.
2. **Optimize `draft_attn16`** — est. 1–2 h.
   - Why: every draft round scans the 2048-row ring for 16 rows × 32 query
     heads × 5 layers; currently one warp per (row, head), re-reading KV.
   - Do: share each KV head across its 4 query heads (8 KV / 32 Q in the
     drafter) and tile the 16 noise rows together; keep bidirectional block
     mask + causal ring window exact.
   - Files: `dflash_kernels.py` (`draft_attn16`), `dflash.py`; test
     `test_dflash_kernels.py`.
3. **FP16 (optionally INT8) target KV cache** — est. 3–5 h.
   - Why: KV is fp32 today; fp16 halves KV bytes and memory, int8 quarters
     it. Combined with step 1 this cuts long-context attention traffic 2–8×
     and frees ~0.45 GB at 8192 ctx (more for bigger `max_seq`).
   - Do: store K/V as fp16 (or int8 with per-head/per-token scales); update
     writers (`kv_copy`, `kv_copy_rows`, `qknorm_rope_kv_rows`) and all
     readers (decode `attn_warp_decode`, prefill `attn_warp_prefill`,
     verify `attn_split`/`attn_split_merge`, draft tap/context code stays
     BF16); validate against batch-1/Stage 1 outputs and note any near-tie
     token flips.
   - Files: `muse_model.py` (`L.kc`/`L.vc` allocation), `prefill_kernels.py`,
     `kernels.py`; tests `test_kernels.py`, `test_prefill_kernels.py`,
     `test_splitk_attn.py`.
4. **Prefill / TTFT improvement** — est. 4–8 h (optional after decode).
   - Current 1024-token prefill 556 tok/s (~1.84 s; ~4–5 s for 2.4K) vs
     Strata ~1.8–1.9K tok/s. Add double-buffered `cp.async`-style MMA
     pipelining and/or larger token tiles in `q4gemm_mma32`/`mma16` prefill;
     target 800–1200 tok/s. Doesn't change decode tok/s but improves long
     prompt time-to-first-token.
   - Files: `prefill_kernels.py` (`q4gemm_mma32`, `q4gemm_mma16_c*`,
     `q4gemm_mma`), `muse_model.py` prefill chunking; test
     `test_mma_prefill.py`, `validate_stage3.py`, `validate_stage4.py`.

**Acceptance checks for P0:** `validate_longctx.py` shows 2422-token round
≤ ~50 ms and 716-token ≥ ~95 tok/s; kernel tests pass; `validate_stage4.py`
greedy tokens unchanged except documented near-ties.

## Priority 1 — Normal conversation & general decode

On the 220 W card expect +10–30% from draft-side work; 250 tok/s on general
chat needs ~350 W-class power (same code scales ~1.4–1.6×).

1. **Draft precision A/B** — est. 1–2 h.
   - Compare default W4A8 (`use_a8=True`) with exact W4A16
     (`MUSE_DFLASH_A16=1`) acceptance on chat/code prompts. If A16 accepts
     more tokens, try hybrid precision (A16 on sensitive draft layers, A8 on
     the rest) to keep draft cost near ~6 ms.
   - Files: `dflash.py`, `muse_model.py`; add a small `validate_acceptance.py`.
2. **Multi-branch / tree speculative drafting** — est. 4–8 h prototype.
   - Idea: use the 16-token verify budget for several short branches from the
     drafter’s top-k/selector candidates instead of one 15-token chain; verify
     all rows in one MMA pass and accept the longest matching branch. Potential
     +10–30% accepted tokens/round on uncertain chat/prose where a single
     chain diverges early; higher complexity and needs careful KV/tap rollback.
   - Files: `muse_model.py` (`greedy_dflash`, `verify_dflash`), `dflash.py`
     (`generate`), `dflash_kernels.py` (selector top-k outputs already exist).
3. **Hybrid suffix/n-gram drafter + adaptive verify** — est. 2–4 h.
   - Reuse `greedy_spec` suffix logic for repetitive chat/code segments and
     back off to shorter verify blocks when recent acceptance is ~0. Helps
     boilerplate/lists; little on prose.
4. **Power-scaling study** — requires a 300–350 W GPU/instance.
   - Run `validate_stage4.py` + `validate_longctx.py` on stock power (~350 W)
     and record round ms/tok/s; expected 42 ms → ~26–30 ms (normal chat
     171 → ~250, raw code 204 → ~290).

## Priority 2 — Accuracy, validation, robustness

- [ ] Re-run `validate_stage1.py` / `validate_stage2.py` against captured
      llama.cpp refs (the `/root/museref/p1..p4.json` files are optional and
      not shipped) after Stage 4 numerical paths; document remaining near-tie
      flips between batch-1, MMA, split-K, W4A8 and W4A16 drafts.
- [ ] Add a self-contained deterministic equivalence test across prompts:
      batch-1 vs MMA prefill vs `verify_dflash`; record exact-token match rate
      and first-diff positions.
- [ ] Long-context retrieval tests over >2048 prompts (ring wrap, tap
      eviction, context append 16-row chunks); verify draft ring index math
      when `pos >= 2048`.
- [ ] Optional PyTorch assistant reference test (skip if torch absent) for
      draft context/KV and proposals regression.
- [ ] Validate fp16/int8 KV greedy outputs against fp32 baseline (quantify
      divergence on near-tie prompts).

## Priority 3 — Serving & cleanup

- [ ] Streaming SSE responses (`stream: true`), stop sequences, tool-call
      parsing, bounded request queue; optional API key / non-loopback bind.
- [ ] Expose timing stats/metrics (rounds, acceptance, draft ms, verify ms,
      KV cache memory, context length) in `/health` or `/metrics`.
- [ ] Cleanup: remove unused `_gen_q4gemm_mma16_opt` in `prefill_kernels.py`
      and the debug `bf16_residual` branch in `muse_model.py`; re-check
      split-K vs plain GEMM under higher clocks; revisit the packed-weight
      layout experiment (`q4pack`: 5–15% isolated kernel gains, ~0% steady at
      220 W) if power increases or for prefill.
- [ ] Vision encoder (target shard 4) is out of scope for the text engine.

## Immediate next actions (when the GPU instance is available)

1. Sync repo to `/root/silicon-llm/...`, confirm `serve_muse.py` healthy.
2. Run baseline `python3 validate_longctx.py` and `python3 validate_stage4.py`.
3. Implement P0.1 + P0.2 (attention shared-KV + `draft_attn16`), re-run
   `validate_longctx.py`, compare 230/716/2422 tok/s and ms/round.
4. Implement P0.3 (fp16 KV cache), run all kernel tests + validations.
5. Commit, update `benchmarks/muse-glimmer-1.5-30b-rtx3090-ptx-stage4.md`
   (or a new stage5 note), then proceed to P1.1 A/B.

Useful commands:

```bash
python3 test_splitk_attn.py
python3 test_prefill_kernels.py
python3 test_dflash_kernels.py
python3 test_fused_target.py
python3 validate_stage4.py
python3 validate_longctx.py
```
