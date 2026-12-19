#!/usr/bin/env python3
"""Stage 4 validation & benchmarks: DFlash-2 assistant speculative decode.

Checks:
  * DFlash kernel unit tests live in test_dflash_kernels.py / test_fused_target.py
  * Greedy tokens of greedy_dflash vs batch-1 sequential decode after MMA prefill
    (near-tie flips from batched int8 reduction order are reported)
  * Prefill throughput (MMA) and decode throughput / acceptance on chat + code
    prompts, and batch-1 baseline for comparison
"""
import time
import numpy as np
from tokenizers import Tokenizer
from muse_model import Engine, MODEL_DIR, BOS_ID, EOS_ID
from run_muse import render_chat

tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
eng = Engine(max_seq=8192, verbose=False)
assert eng.draft_enabled, "assistant weights not found (META assistant dir)"


def prefill_bench():
    text = "The quick brown fox jumps over the lazy dog. " * 200
    long_ids = ([BOS_ID] + tok.encode(text, add_special_tokens=False).ids)[:1024]
    for T in (13, 32, 128, 1024):
        ii = long_ids[:T]
        t0 = time.perf_counter()
        eng.prefill(ii, mma=True)
        dt = time.perf_counter() - t0
        print(f"prefill {T:4d} tok mma: {dt*1e3:7.1f} ms ({T/dt:.1f} tok/s)")


def baseline_case(ids, max_new):
    eng.prefill(ids, mma=True)
    pos = len(ids)
    out = []
    t0 = time.perf_counter()
    nxt = eng.next_token_fast()
    for j in range(max_new):
        out.append(nxt)
        if j == max_new - 1:
            break
        eng.step(nxt, pos)
        pos += 1
        nxt = eng.next_token_fast()
    return out, time.perf_counter() - t0


def dflash_case(name, text, max_new, chat=False, effort="low"):
    if chat:
        ids = [BOS_ID] + tok.encode(
            render_chat([{"role": "user", "content": text}],
                        reasoning_effort=effort), add_special_tokens=False).ids
    else:
        ids = [BOS_ID] + tok.encode(text, add_special_tokens=False).ids
    t0 = time.perf_counter()
    out = eng.greedy_dflash(ids, max_new=max_new, stop_ids=(EOS_ID,))
    total = time.perf_counter() - t0
    st = eng.last_spec_stats
    r = max(1, st["rounds"])
    eng.dflash_last = out
    eng.dflash_prompt = ids
    msg = (f"[{name:10s}] p={len(ids):3d} out={len(out):3d} "
           f"{st['tok_s']:6.1f} tok/s | rounds={st['rounds']:2d} "
           f"em/round={len(out)/r:4.1f} acc={st['acceptance']:.2f} "
           f"ms/round={st['seconds']/r*1e3:5.1f} total={total:.2f}s")
    print(msg, flush=True)
    print("   ", repr(tok.decode(out[:56])), flush=True)
    return out


def correctness_check():
    # deterministic arithmetic prompt: compare 48 greedy tokens vs batch-1
    prompt = "Q: What is 17 * 23?\nA: "
    ids = [BOS_ID] + tok.encode(prompt, add_special_tokens=False).ids
    base, dt_base = baseline_case(ids, 48)
    df = eng.greedy_dflash(ids, max_new=48, stop_ids=(EOS_ID,))
    same = sum(1 for a, b in zip(base, df) if a == b)
    first = next((i for i, (a, b) in enumerate(zip(base, df)) if a != b), None)
    print(f"[correct  ] batch-1 {48/dt_base:5.1f} tok/s vs DFlash "
          f"{eng.last_spec_stats['tok_s']:6.1f} tok/s | identical prefix "
          f"{same}/48 (first diff {first})")


def main():
    print(f"GPU: {eng.g.name}  max_seq={eng.max_seq}  draft={eng.draft_enabled}")
    prefill_bench()
    correctness_check()
    dflash_case("loop_raw", "Q: What is 17 * 23?\nA: ", 96)
    dflash_case("reason", "Compute the integer sequence a(0)=1, a(n)=3*a(n-1)+1 "
                "for n=1..12. List the values, then give the last value as "
                "ANSWER: <digits>.", 200, chat=True)
    dflash_case("cpp_chat", "Write a C++17 program that prints the numbers 1 to 100, "
                "replacing multiples of 3 with Fizz and multiples of 5 with Buzz.",
                160, chat=True)
    dflash_case("cpp_raw", "Write a C++17 function that reverses a singly linked "
                "list iteratively.\n\n```cpp\n", 128)
    dflash_case("short", "What is the capital of France? Answer in one short sentence.",
                64, chat=True)
    dflash_case("story", "In a quiet village by the sea, an old lighthouse keeper",
                96)


if __name__ == "__main__":
    main()
