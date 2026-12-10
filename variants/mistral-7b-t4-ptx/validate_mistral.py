#!/usr/bin/env python3
"""Compare Mistral-7B T4 PTX logits with Hugging Face.

Two phases in separate processes: our Q8 engine (~8 GB) and HF BF16
weights (~14.5 GB) do not co-reside on a 15 GB T4, so (unlike the smaller
variants) this cannot run in one process.  With no --phase it orchestrates
both phases as subprocesses:

    python3 validate_mistral.py --prompt "What is the capital of France?"
    python3 validate_mistral.py --phase ours --batched   # or step loop
    python3 validate_mistral.py --phase hf
"""
import argparse
import subprocess
import sys

import numpy as np

DEFAULT_OUT = "/tmp/mistral_validate.npz"


def phase_ours(args):
    from mistral_model import Engine, load_tokenizer, chat_prompt

    tok = load_tokenizer()
    ids = tok.encode(chat_prompt(args.prompt), add_special_tokens=False).ids
    print("ids", ids, flush=True)

    eng = Engine(device=0, max_seq=2048)
    if args.batched:
        eng.prefill(ids)
    else:
        for i, t in enumerate(ids):
            eng.step(t, i, want_logits=(i == len(ids) - 1))
    ours = eng.logits_np()
    np.savez(args.out, ids=np.array(ids), ours=ours)
    print(f"saved ours logits to {args.out}: top1={tok.decode([int(np.argmax(ours))])!r}")


def phase_hf(args):
    import torch
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging

    from mistral_model import load_tokenizer, MODEL_DIR

    d = np.load(args.out)
    ids = d["ids"].tolist()
    ours = d["ours"]
    tok = load_tokenizer()
    print("ids", ids, flush=True)

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16, device_map=args.hf_device).eval()
    except torch.OutOfMemoryError:
        print("HF BF16 alone does not fit the GPU; offloading overflow layers to CPU")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16, device_map="auto",
            max_memory={"cuda:0": "13GiB", "cpu": "8GiB"},
            offload_folder="/tmp/opencode/mistral-offload").eval()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=model.device))
    ref = out.logits[0, -1].float().cpu().numpy()

    cos = float(np.dot(ours, ref) / (np.linalg.norm(ours) * np.linalg.norm(ref)))
    print(f"logits cosine={cos:.6f}  max|d|={np.max(np.abs(ours-ref)):.3f}")
    print("ours top5:", [(tok.decode([int(i)]), float(ours[i])) for i in np.argsort(-ours)[:5]])
    print(" ref top5:", [(tok.decode([int(i)]), float(ref[i])) for i in np.argsort(-ref)[:5]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="What is the capital of France?")
    ap.add_argument("--hf-device", default="cuda:0")
    ap.add_argument("--batched", action="store_true",
                    help="ours phase: batched GEMM prefill instead of the step loop")
    ap.add_argument("--phase", choices=["ours", "hf", "all"], default="all")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    if args.phase == "ours":
        phase_ours(args)
    elif args.phase == "hf":
        phase_hf(args)
    else:
        cmd = [sys.executable, __file__, "--phase", "ours",
               "--prompt", args.prompt, "--out", args.out]
        if args.batched:
            cmd.append("--batched")
        subprocess.run(cmd, check=True)
        subprocess.run([sys.executable, __file__, "--phase", "hf",
                        "--hf-device", args.hf_device, "--out", args.out], check=True)


if __name__ == "__main__":
    main()
