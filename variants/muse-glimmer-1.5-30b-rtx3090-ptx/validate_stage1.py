#!/usr/bin/env python3
"""Validate the Stage 1 engine against llama.cpp greedy references.

References (captured from llama-server /completion with temperature 0, top_k 1,
48 tokens, n_probs 5) live in /root/museref/p{1..4}.json:
  {"prompt": str, "response": {tokens_evaluated, completion_probabilities[...]}}

For each prompt: tokenize (BOS + prompt) and check the token count; run the PTX
engine; compare the 48 greedy tokens and top-5 probability ordering.
"""
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from muse_model import Engine, MODEL_DIR, BOS_ID, EOS_ID

REF_DIR = Path("/root/museref")


def load_tok():
    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


def main():
    tok = load_tok()
    eng = Engine(max_seq=4096)
    for name in ("p1", "p2", "p3", "p4"):
        ref = json.load(open(REF_DIR / f"{name}.json"))
        resp = ref["response"]
        prompt = ref["prompt"]
        ids = [BOS_ID] + tok.encode(prompt, add_special_tokens=False).ids
        cp = resp["completion_probabilities"]
        ref_ids = [c["id"] for c in cp]
        print(f"\n===== {name}: prompt={prompt!r} tokens={len(ids)} "
              f"(llama.cpp evaluated {resp['tokens_evaluated']}) =====", flush=True)
        assert len(ids) == resp["tokens_evaluated"], (len(ids), resp["tokens_evaluated"])

        # prefill
        import time
        t0 = time.time()
        for i, t in enumerate(ids):
            eng.step(t, i)
        pre = time.time() - t0
        pos = len(ids)

        ours = []
        matches = 0
        top5_hits = 0
        lp_diffs = []
        first_bad = None
        t0 = time.time()
        for j in range(len(ref_ids)):
            z = eng.final_logits().astype(np.float64)
            # log-softmax
            m = z.max()
            lse = m + np.log(np.exp(z - m).sum())
            lprobs = z - lse
            top5 = np.argsort(-lprobs)[:5]
            ref_top5 = [t["id"] for t in cp[j]["top_logprobs"][:5]]
            pred = int(top5[0])
            ours.append(pred)
            if pred == ref_ids[j]:
                matches += 1
                if j < len(ref_ids):
                    lp_diffs.append(abs(float(lprobs[pred]) - float(cp[j]["top_logprobs"][0]["logprob"])))
            else:
                if first_bad is None:
                    first_bad = (j, pred, ref_ids[j])
            top5_hits += len(set(int(x) for x in top5) & set(int(x) for x in ref_top5))
            if j == len(ref_ids) - 1:
                break
            eng.step(pred, pos)
            pos += 1
        dt = time.time() - t0
        print(f"prefill {len(ids)} tok in {pre:.2f}s ({len(ids)/pre:.1f} tok/s) | "
              f"decode {len(ref_ids)-1} steps in {dt:.2f}s "
              f"({(len(ref_ids)-1)/dt:.1f} tok/s)", flush=True)
        print(f"greedy match: {matches}/{len(ref_ids)} | top-5 overlap: {top5_hits}/{5*len(ref_ids)} | "
              f"mean |dlogprob|: {np.mean(lp_diffs) if lp_diffs else float('nan'):.4f}", flush=True)
        if first_bad:
            j, pred, r = first_bad
            print(f"first mismatch at token {j}: ours={pred} ({tok.decode([pred])!r}) "
                  f"ref={r} ({tok.decode([r])!r})", flush=True)
        print("our text:", repr(tok.decode([int(x) for x in ours])), flush=True)


if __name__ == "__main__":
    main()
