#!/usr/bin/env python3
"""Compare SmolLM3-3B T4 PTX logits with Hugging Face."""
import argparse
import numpy as np
import torch

from smollm3_model import Engine, load_tokenizer, chat_prompt, MODEL_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="What is the capital of France?")
    ap.add_argument("--hf-device", default="cuda:0")
    ap.add_argument("--batched", action="store_true",
                    help="use batched GEMM prefill instead of the step loop")
    args = ap.parse_args()

    tok = load_tokenizer()
    ids = tok.encode(chat_prompt(args.prompt), add_special_tokens=False).ids
    print("ids", ids)

    eng = Engine(device=0, max_seq=2048)
    if args.batched:
        eng.prefill(ids)
    else:
        for i, t in enumerate(ids):
            eng.step(t, i, want_logits=(i == len(ids) - 1))
    ours = eng.logits_np()

    from transformers import AutoModelForCausalLM
    from transformers.utils import logging
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map=args.hf_device).eval()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=args.hf_device))
    ref = out.logits[0, -1].float().cpu().numpy()

    cos = float(np.dot(ours, ref) / (np.linalg.norm(ours) * np.linalg.norm(ref)))
    print(f"logits cosine={cos:.6f}  max|d|={np.max(np.abs(ours-ref)):.3f}")
    print("ours top5:", [(tok.decode([int(i)]), float(ours[i])) for i in np.argsort(-ours)[:5]])
    print(" ref top5:", [(tok.decode([int(i)]), float(ref[i])) for i in np.argsort(-ref)[:5]])


if __name__ == "__main__":
    main()
