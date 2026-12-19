#!/usr/bin/env python3
"""Validate & benchmark the Stage 2 batched prefill path.

1) Prefill vs batch-1: logits for the last prompt token and top-5 logprobs.
2) 48-token greedy vs the llama.cpp references used in Stage 1.
3) Prefill throughput on a 1024-token prompt for tb=8 / tb=16.
"""
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from muse_model import Engine, MODEL_DIR, BOS_ID, VOCAB

REF_DIR = Path("/root/museref")


def lsm(z):
    z = z.astype(np.float64)
    m = z.max()
    return z - (m + np.log(np.exp(z - m).sum()))


def main():
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    eng = Engine(max_seq=4096, verbose=False)

    for name in ("p1", "p2", "p3", "p4"):
        ref = json.load(open(REF_DIR / f"{name}.json"))
        resp = ref["response"]
        prompt = ref["prompt"]
        ids = [BOS_ID] + tok.encode(prompt, add_special_tokens=False).ids
        cp = resp["completion_probabilities"]
        ref_ids = [c["id"] for c in cp]

        # batch-1 reference logits
        for i, t in enumerate(ids):
            eng.step(t, i)
        lg1 = eng.final_logits().copy()

        # batched prefill
        t0 = time.perf_counter()
        eng.prefill(ids, tb=8)
        pre_s = time.perf_counter() - t0
        lgp = eng.final_logits().copy()
        d = np.max(np.abs(lgp - lg1)) / np.max(np.abs(lg1))
        l1, lp = lsm(lg1), lsm(lgp)
        t1, tp = int(np.argmax(l1)), int(np.argmax(lp))

        matches = 0
        top5_hits = 0
        lp_diffs = []
        ours = []
        pos = len(ids)
        nxt = eng.next_token_fast()
        t0 = time.perf_counter()
        for j in range(len(ref_ids)):
            z = lgp if j == 0 else eng.final_logits().astype(np.float64)
            lz = lsm(z)
            top5 = np.argsort(-lz)[:5]
            ours.append(int(top5[0]))
            if int(top5[0]) == ref_ids[j]:
                matches += 1
                lp_diffs.append(abs(float(lz[top5[0]]) - float(cp[j]["top_logprobs"][0]["logprob"])))
            ref_top5 = [t["id"] for t in cp[j]["top_logprobs"][:5]]
            top5_hits += len(set(map(int, top5)) & set(map(int, ref_top5)))
            if j == len(ref_ids) - 1:
                break
            eng.step(int(top5[0]), pos)
            pos += 1
            lgp = None
        dec_s = time.perf_counter() - t0
        print(f"\n== {name} tokens={len(ids)} prompt={prompt!r}")
        print(f"  prefill {len(ids)} tok in {pre_s*1e3:.1f} ms ({len(ids)/pre_s:.1f} tok/s, tb=8)")
        print(f"  batch1-vs-prefill logits: max rel diff {d:.2e}, "
              f"top1 same={t1==tp}, logprob(top1) diff {abs(float(l1[t1]-lp[tp])):.4f}")
        print(f"  vs llama.cpp: greedy {matches}/{len(ref_ids)}, "
              f"top-5 overlap {top5_hits}/{5*len(ref_ids)}, "
              f"mean |dlogprob| {np.mean(lp_diffs) if lp_diffs else float('nan'):.4f}")
        print(f"  ours: {tok.decode(ours)!r}")

    # prefill throughput on a long prompt
    text = "The quick brown fox jumps over the lazy dog. " * 200
    long_ids = ([BOS_ID] + tok.encode(text, add_special_tokens=False).ids)[:1024]
    for tb in (8, 16):
        t0 = time.perf_counter()
        eng.prefill(long_ids, tb=tb)
        dt = time.perf_counter() - t0
        print(f"\nprefill {len(long_ids)} tok tb={tb}: {dt:.3f}s = {len(long_ids)/dt:.1f} tok/s")
        # quick sanity: next token after prefill
        nxt = eng.next_token_fast()
        print(f"  next token: {nxt} ({tok.decode([nxt])!r})")


if __name__ == "__main__":
    main()
