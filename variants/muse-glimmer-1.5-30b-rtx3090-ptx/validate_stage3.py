#!/usr/bin/env python3
"""Stage 3 validation & benchmarks: tensor-core prefill + suffix-draft speculation."""
import time
import numpy as np
from tokenizers import Tokenizer
from muse_model import Engine, MODEL_DIR, BOS_ID

tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
eng = Engine(max_seq=4096, verbose=False)


def prefill_bench():
    text = "The quick brown fox jumps over the lazy dog. " * 200
    long_ids = ([BOS_ID] + tok.encode(text, add_special_tokens=False).ids)[:1024]
    for mma in (True, False):
        t0 = time.perf_counter(); eng.prefill(long_ids, mma=mma); dt = time.perf_counter() - t0
        print(f"prefill 1024 mma={mma}: {dt:.3f}s = {1024/dt:.1f} tok/s")
    for T in (13, 32, 64, 128):
        ii = long_ids[:T] if T > 1 else long_ids[:1]
        t0 = time.perf_counter(); eng.prefill(ii, mma=True); dt = time.perf_counter() - t0
        print(f"prefill {T:3d} tok mma: {dt*1e3:.1f} ms ({T/dt:.1f} tok/s)")


def spec_case(name, prompt, max_new):
    ids = [BOS_ID] + tok.encode(prompt, add_special_tokens=False).ids
    # baseline: mma prefill + batch-1 greedy
    eng.prefill(ids, mma=True)
    pos = len(ids)
    base = []
    t0 = time.perf_counter()
    for j in range(max_new):
        nx = eng.next_token_fast()
        base.append(nx)
        if j == max_new - 1:
            break
        eng.step(nx, pos); pos += 1
    dt_base = time.perf_counter() - t0
    t0 = time.perf_counter()
    spec = eng.greedy_spec(ids, max_new=max_new, draft_k=8)
    dt_spec = time.perf_counter() - t0
    same = base == spec
    print(f"[{name:7s}] base {max_new/dt_base:5.1f} tok/s | spec {max_new/dt_spec:6.1f} tok/s "
          f"({max_new/dt_spec/(max_new/dt_base):.2f}x) | identical={same} | "
          f"{tok.decode(spec)[:60]!r}")


if __name__ == "__main__":
    prefill_bench()
    spec_case("p4_loop", "Q: What is 17 * 23?\nA: ", 96)
    spec_case("p1_loop", "The capital of France is", 96)
    spec_case("p3_story", "In a quiet village by the sea, an old lighthouse keeper", 64)
    spec_case("fib_code", "def fibonacci(n):\n    if n <= 1:\n        return n\n", 96)
    ids = [BOS_ID] + tok.encode("Q: What is 17 * 23?\nA: ", add_special_tokens=False).ids
    eng.greedy_spec(ids, max_new=96, draft_k=8, verbose=True)
