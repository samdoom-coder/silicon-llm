#!/usr/bin/env python3
"""Token-for-token check: HF Qwen3-0.6B on GPU 1 vs the PTX engine on GPU 0."""
import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

from t4_qwen06 import Engine, load_tokenizer, EOS, MODEL_DIR

PROMPT = "Once upon a time, in a city powered entirely by GPUs,"
N = 32

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
ids = tok.encode(PROMPT, add_special_tokens=False)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:1")
model.eval()
with torch.no_grad():
    out = model.generate(torch.tensor([ids], device="cuda:1"), max_new_tokens=N,
                         do_sample=False, pad_token_id=0)
hf_ids = out[0, len(ids):].tolist()
print("HF :", repr(tok.decode(hf_ids)))
del model
torch.cuda.empty_cache()

t = load_tokenizer()
eng = Engine(device=0, max_seq=2048)
for i, x in enumerate(ids):
    eng.step(x, i, want_logits=(i == len(ids) - 1))
ours = []
pos = len(ids)
for _ in range(N):
    nxt = int(eng.logits_np().argmax())
    ours.append(nxt)
    if nxt == EOS:
        break
    eng.step(nxt, pos)
    pos += 1
print("PTX:", repr(t.decode(ours)))
print(f"MATCH {sum(a==b for a,b in zip(hf_ids, ours))}/{min(len(hf_ids),len(ours))}")
print("hf ids  ", hf_ids[:16])
print("ours ids", ours[:16])
