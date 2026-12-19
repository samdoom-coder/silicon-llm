#!/usr/bin/env python3
"""Long-context decode baseline for Stage 4+ (RTX 3090, DFlash-2 greedy).

Runs the same retrieval-style chat prompt at three prompt lengths that fit the
8192 context window and reports decode throughput, draft acceptance, emitted
tokens/round and ms/round. Use before/after attention & KV-cache changes.
"""
import time

from tokenizers import Tokenizer

from muse_model import Engine, MODEL_DIR, BOS_ID, EOS_ID
from run_muse import render_chat

REPEATS = (8, 35, 130)   # ~230, ~716, ~2422 prompt tokens
MAX_NEW = 64


def main():
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    eng = Engine(max_seq=8192, verbose=False)
    print(f"GPU: {eng.g.name}  max_seq={eng.max_seq}  draft={eng.draft_enabled}",
          flush=True)
    for repeat in REPEATS:
        body = "".join(
            "Item %d: The quick brown fox jumps over the lazy dog near the old lighthouse. " % i
            for i in range(repeat))
        prompt = render_chat([{"role": "user", "content": body +
                               "\n\nWhat animal is mentioned repeatedly in the text above? Answer in one word."}],
                             reasoning_effort="low")
        ids = [BOS_ID] + tok.encode(prompt, add_special_tokens=False).ids
        t0 = time.perf_counter()
        out = eng.greedy_dflash(ids, max_new=MAX_NEW, stop_ids=(EOS_ID,))
        total = time.perf_counter() - t0
        st = eng.last_spec_stats
        r = max(1, st["rounds"])
        print(f"p={len(ids):4d} out={len(out):2d} total={total:5.2f}s "
              f"decode={st['tok_s']:6.1f} tok/s rounds={st['rounds']:2d} "
              f"em/r={len(out)/r:4.2f} acc={st['acceptance']:.2f} "
              f"ms/r={st['seconds']/r*1e3:5.1f} | {tok.decode(out[:32])!r}",
              flush=True)


if __name__ == "__main__":
    main()
