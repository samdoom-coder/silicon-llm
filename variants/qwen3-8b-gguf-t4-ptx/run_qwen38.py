#!/usr/bin/env python3
"""Run Qwen3-8B Q8_0 GGUF on the T4 PTX engine."""
import argparse
import time
from qwen38_model import Engine, load_tokenizer, chat_prompt, EOS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="What is the capital of France?")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--raw", action="store_true", help="skip the Qwen3 chat template")
    ap.add_argument("--no-think", action="store_true", help="append /no_think")
    args = ap.parse_args()
    tok = load_tokenizer()
    text = args.prompt if args.raw else chat_prompt(
        args.prompt + (" /no_think" if args.no_think else ""))
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids:
        raise SystemExit("empty prompt")
    if len(ids) + args.max_new + 1 > args.max_seq:
        raise SystemExit(f"prompt + max-new exceeds max-seq ({args.max_seq})")
    eng = Engine(device=args.gpu, max_seq=args.max_seq)
    t0 = time.time()
    for i, t in enumerate(ids):
        eng.step(t, i, want_logits=(i == len(ids) - 1))
    pre = time.time() - t0
    print(f"prefill {len(ids)} tok in {pre:.3f}s ({len(ids)/pre:.1f} tok/s)", flush=True)
    nxt = eng.argmax()
    out, pos, steps = [], len(ids), 0
    t0 = time.time()
    while nxt != EOS and len(out) < args.max_new:
        out.append(nxt)
        if len(out) >= args.max_new:
            break
        eng.step(nxt, pos, want_logits=True)
        pos += 1
        steps += 1
        nxt = eng.argmax()
    dt = time.time() - t0
    print(f"generated {len(out)} tok, {steps} decode steps in {dt:.3f}s "
          f"({steps/dt if dt else 0:.1f} tok/s)")
    print("OUTPUT:", repr(tok.decode(out)))


if __name__ == "__main__":
    main()
