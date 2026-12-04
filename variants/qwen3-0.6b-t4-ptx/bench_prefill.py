#!/usr/bin/env python3
import time
import numpy as np
from t4_qwen06 import Engine, load_tokenizer

tok = load_tokenizer()
text = ("The history of the computer is a story of innovation, perseverance, and the "
        "relentless pursuit of knowledge. ") * 8
ids = tok.encode(text, add_special_tokens=False).ids
print("prompt tokens:", len(ids))

e1 = Engine(device=0)
t0 = time.time(); e1.prefill(ids); t1 = time.time() - t0
lg1 = e1.logits_np()
print(f"batched prefill: {t1:.3f}s  {len(ids)/t1:.1f} tok/s")

e2 = Engine(device=0)
t0 = time.time()
for i, x in enumerate(ids):
    e2.step(x, i, want_logits=(i == len(ids) - 1))
t2 = time.time() - t0
lg2 = e2.logits_np()
print(f"token loop:      {t2:.3f}s  {len(ids)/t2:.1f} tok/s")
print(f"batch/token speedup: {t2/t1:.2f}x")
cos = float(np.dot(lg1, lg2) / (np.linalg.norm(lg1) * np.linalg.norm(lg2)))
print(f"logits cosine batch vs loop: {cos:.8f}  argmax {np.argmax(lg1)} vs {np.argmax(lg2)}")
