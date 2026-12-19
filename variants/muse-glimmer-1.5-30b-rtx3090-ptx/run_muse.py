#!/usr/bin/env python3
"""Run the Muse Glimmer 1.5 30B text engine on RTX 3090 (Stages 1-4).

Examples:
  # raw completion (greedy)
  python3 run_muse.py --prompt "The capital of France is" --max-new 48

  # DFlash-2 speculative decode (greedy; requires assistant weights)
  python3 run_muse.py --chat --prompt "What is the capital of France?" \
      --reasoning-effort low --max-new 64 --dflash

  # chat mode (renders the Muse Glimmer chat_template.jinja text format)
  python3 run_muse.py --chat --prompt "What is the capital of France?" \
      --reasoning-effort low --max-new 128

  # sampling (temperature/top-k/top-p/min-p from the model card)
  python3 run_muse.py --chat --prompt "Write a haiku about autumn." \
      --temperature 1.0 --top-k 64 --top-p 0.95 --min-p 0.05 --max-new 128
"""
import argparse
import datetime
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from muse_model import (
    Engine, MODEL_DIR, BOS_ID, EOS_ID, PAD_ID,
    VOCAB, OUTPUT_MULTIPLIER, FINAL_LOGIT_SOFTCAP,
)

# Muse Glimmer chat template constants (chat_template.jinja)
REASONING_STRENGTH = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
CUTOFF_DATE = "2026-02-28"
# added/special tokens used by the template and ATEM tool-call format
SPECIAL_TOKENS = {
    "<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>",
    "<|eot|>", "<|eom|>", "<|patch|>", "<|video|>",
}


def esc(s: str) -> str:
    return (str(s).replace("<|", "< |")
                  .replace("<image>", "< image>")
                  .replace("<video>", "< video>"))


def render_chat(messages, reasoning_effort="low", current_date=None, add_generation_prompt=True):
    """Render the Muse Glimmer chat template for plain text conversations.

    Mirrors the checkpoint's chat_template.jinja (no tools / response_format):
      <bos><|start|>system<|message|>...<|eot|>
      <|start|>user<|message|>...<|eot|>
      <|start|>assistant to=user<|message|>...<|eot|>
      <|start|>assistant
    """
    if reasoning_effort not in REASONING_STRENGTH:
        raise ValueError(f"unsupported reasoning_effort: {reasoning_effort}")
    if current_date is None:
        current_date = datetime.date.today().isoformat()
    msgs = list(messages)
    instructions = None
    if msgs and msgs[0]["role"] in ("system", "developer"):
        instructions = esc(msgs[0]["content"])
        msgs = msgs[1:]

    parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        f"Knowledge cutoff: {CUTOFF_DATE}.",
        f"Current date: {current_date}.",
    ]
    if instructions:
        parts.append(instructions)
    if "reasoning strength:" not in (instructions or "").lower():
        parts.append(f"Reasoning strength: {REASONING_STRENGTH[reasoning_effort]}.")
    parts.append('# Valid recipients: "self", "commentary", "user".')
    out = "<|begin_of_text|><|start|>system<|message|>" + "\n\n".join(parts) + "<|eot|>"

    for i, m in enumerate(msgs):
        role = m["role"]
        content = esc(m.get("content") or "")
        if role in ("system", "developer"):
            out += f"<|start|>{role}<|message|>{content}<|eot|>"
        elif role == "user":
            out += f"<|start|>user<|message|>{content}<|eot|>"
        elif role == "assistant":
            rc = m.get("reasoning_content") or m.get("reasoning")
            if rc:
                out += f"<|start|>assistant to=self<|message|>{esc(rc)}<|eom|>"
            if content:
                out += f"<|start|>assistant to=user<|message|>{content}<|eot|>"
        else:
            raise ValueError(f"unsupported role: {role}")
    if add_generation_prompt:
        out += "<|start|>assistant"
    return out


def sample_token(logits, rng, temperature=1.0, top_k=64, top_p=0.95, min_p=0.05):
    if temperature <= 0:
        return int(np.argmax(logits))
    z = logits.astype(np.float64) / temperature
    order = np.argsort(-z)
    zs = z[order]
    probs = np.exp(zs - zs[0])
    probs /= probs.sum()
    if top_k and top_k > 0:
        probs[top_k:] = 0.0
    if min_p and min_p > 0:
        probs[probs < min_p * probs.max()] = 0.0
    if top_p and top_p < 1.0:
        csum = np.cumsum(probs)
        cutoff = np.searchsorted(csum, top_p)
        probs[cutoff + 1:] = 0.0
    probs /= probs.sum()
    return int(order[rng.choice(len(probs), p=probs)])


def clean_chat_output(text, tok):
    """Strip generation-control specials / recipient prefix from decoded chat text."""
    for marker in ("<|eot|>", "<|eom|>", "<|end_of_text|>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    # assistant chat answers are emitted with a " to=user<|message|>" or " to=user"
    # recipient header; the tokenizer decode of specials is skipped already, but
    # plain-text recipient leftovers may prefix the answer.
    if text.lstrip().startswith("to=user"):
        text = text.split("to=user", 1)[1]
        if text.startswith(" "):
            text = text[1:]
        if "<|message|>" in text:
            text = text.split("<|message|>", 1)[1]
        elif text.startswith("<|message|>"):
            text = text[len("<|message|>"):]
    if text.startswith(" "):
        text = text[1:]
    return text



TOK_START, TOK_MSG, TOK_EOM, TOK_EOT, TOK_END = 200022, 200023, 200007, 200008, 200001


class ChatParser:
    """Parse the model's ATEM recipient stream into reasoning + user content.

    Raw form: ' to=self<|message|>reasoning<|eom|><|start|>assistant to=user
    <|message|>answer<|eot|>...'  Generation stops at the first <|eot|> of a
    user-facing message (or <|end_of_text|>).
    """

    def __init__(self, tok):
        self.tok = tok
        self.buf = []
        self.cur = []
        self.recipient = None
        self.reasoning = []
        self.content = []
        self.done = False

    def feed(self, tid: int):
        if tid == TOK_START:
            self.buf = []
            self.cur = []
            self.recipient = None
            return
        if tid == TOK_MSG:
            hdr = self.tok.decode(self.buf, skip_special_tokens=False)
            m = re.search(r"to=(\w+)", hdr)
            self.recipient = m.group(1) if m else "user"
            self.cur = []
            return
        if tid in (TOK_EOM, TOK_EOT):
            body = self.tok.decode(self.cur, skip_special_tokens=False)
            if self.recipient == "user":
                self.content.append(body)
                if tid == TOK_EOT:
                    self.done = True
            elif self.recipient == "self":
                self.reasoning.append(body)
            elif self.recipient == "commentary":
                self.content.append(body)
            self.recipient = None
            self.cur = []
            return
        if tid == TOK_END:
            self.done = True
            return
        if self.recipient is None:
            self.buf.append(tid)
        else:
            self.cur.append(tid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--system", default=None)
    ap.add_argument("--chat", action="store_true", help="render chat template instead of raw completion")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reasoning-effort", default="low",
                    choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--raw-out", action="store_true", help="do not parse chat control tokens")
    ap.add_argument("--dflash", action="store_true",
                    help="DFlash-2 assistant speculative decoding (greedy only; block-16 proposals)")
    ap.add_argument("--spec", action="store_true",
                    help="suffix/n-gram speculative decoding (greedy only; verified with batched MMA passes)")
    ap.add_argument("--draft-k", type=int, default=8, help="max draft tokens per speculative round")
    ap.add_argument("--show-reasoning", action="store_true", help="print parsed reasoning to stderr")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--verbose-load", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    if args.chat:
        msgs = []
        if args.system:
            msgs.append({"role": "system", "content": args.system})
        msgs.append({"role": "user", "content": args.prompt})
        text = render_chat(msgs, reasoning_effort=args.reasoning_effort)
        ids = tok.encode(text, add_special_tokens=False).ids
    else:
        ids = [BOS_ID] + tok.encode(args.prompt, add_special_tokens=False).ids
    if len(ids) + args.max_new >= args.max_seq:
        raise SystemExit(f"prompt ({len(ids)}) + max_new exceeds max_seq ({args.max_seq})")

    eng = Engine(max_seq=args.max_seq, device=args.device, verbose=args.verbose_load)
    rng = np.random.default_rng(args.seed)
    greedy = args.temperature <= 0

    if args.dflash:
        if not greedy:
            raise SystemExit("--dflash requires greedy decoding (--temperature 0)")
        stops = (EOS_ID, 200008) if args.chat else (EOS_ID,)
        t0 = time.perf_counter()
        out_ids = eng.greedy_dflash(ids, max_new=args.max_new, stop_ids=stops,
                                    verbose=False)
        total_s = time.perf_counter() - t0
        st = eng.last_spec_stats
        print(f"dflash decode {st['tokens']} tok in {st['seconds']:.2f}s "
              f"({st['tok_s']:.1f} tok/s) | rounds={st['rounds']} "
              f"accepted={st['accepted']}/{st['draft_tokens']} "
              f"acc={st['acceptance']:.2f} | total {total_s:.2f}s",
              file=sys.stderr)
        parser = ChatParser(tok) if (args.chat and not args.raw_out) else None
        if parser is not None:
            for t in out_ids:
                parser.feed(t)
                if parser.done:
                    break
            reasoning = "".join(parser.reasoning).strip()
            answer = "".join(parser.content).strip()
            if args.show_reasoning and reasoning:
                print(f"[reasoning] {reasoning}", file=sys.stderr)
            print(answer if answer else tok.decode(out_ids, skip_special_tokens=True))
        else:
            print(tok.decode(out_ids, skip_special_tokens=False))
        return

    t0 = time.perf_counter()
    eng.prefill(ids)
    # last-token logits were produced by prefill; for sampling keep them from
    # the GPU buffer, for greedy next_token_fast() can be called directly.
    pre_s = time.perf_counter() - t0
    print(f"prefill {len(ids)} tok in {pre_s:.2f}s ({len(ids)/pre_s:.1f} tok/s)", file=sys.stderr)

    pos = len(ids)
    out_ids = []
    parser = ChatParser(tok) if (args.chat and not args.raw_out) else None
    if args.spec and not greedy:
        raise SystemExit("--spec requires greedy decoding (--temperature 0)")
    if args.spec:
        stops = (EOS_ID, 200008) if args.chat else (EOS_ID,)
        t0 = time.perf_counter()
        out_ids = eng.greedy_spec(ids, max_new=args.max_new, draft_k=args.draft_k,
                                  stop_ids=stops)
        st = eng.last_spec_stats
        print(f"spec decode {st['tokens']} tok in {st['seconds']:.2f}s "
              f"({st['tok_s']:.1f} tok/s) | rounds={st['rounds']} "
              f"draft_rounds={st['draft_rounds']} accepted={st['accepted']}/"
              f"{st['draft_tokens']} acc={st['acceptance']:.2f}", file=sys.stderr)
        if parser is not None:
            for t in out_ids:
                parser.feed(t)
                if parser.done:
                    break
        dec_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    while (not args.spec) and len(out_ids) < args.max_new:
        if greedy:
            nxt = eng.next_token_fast()
        else:
            logits = eng.final_logits()
            nxt = sample_token(logits, rng, args.temperature, args.top_k, args.top_p, args.min_p)
        out_ids.append(nxt)
        if parser is not None:
            parser.feed(nxt)
            if parser.done:
                break
        elif nxt == EOS_ID:
            break
        if len(out_ids) >= args.max_new:
            break
        eng.step(nxt, pos)
        pos += 1
    if not args.spec:
        dec_s = time.perf_counter() - t0
        n_dec = max(1, len(out_ids) - 1)
        print(f"decode {len(out_ids)} tok in {dec_s:.2f}s ({n_dec/dec_s:.1f} tok/s)", file=sys.stderr)

    if parser is not None:
        reasoning = "".join(parser.reasoning).strip()
        answer = "".join(parser.content).strip()
        if args.show_reasoning and reasoning:
            print(f"[reasoning] {reasoning}", file=sys.stderr)
        print(answer if answer else tok.decode(out_ids, skip_special_tokens=True))
    else:
        print(tok.decode(out_ids, skip_special_tokens=False))


if __name__ == "__main__":
    main()
