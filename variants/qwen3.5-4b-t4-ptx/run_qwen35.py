#!/usr/bin/env python3
"""Run the text-only Qwen3.5-4B T4 engine (greedy)."""
import argparse
import time

from qwen35_model import Engine, load_tokenizer, EOS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The history of the computer is a story of")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    tok = load_tokenizer()
    ids = tok.encode(args.prompt, add_special_tokens=False).ids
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
    out = []
    pos = len(ids)
    steps = 0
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
    rate = steps / dt if dt else 0.0
    print(f"generated {len(out)} tok, {steps} decode steps in {dt:.3f}s ({rate:.1f} tok/s)")
    print("OUTPUT:", repr(tok.decode(out)))


if __name__ == "__main__":
    main()
