#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${1:-$ROOT/models/qwen3-0.6b-bf16}"
mkdir -p "$MODEL_DIR"

python3 - "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import hf_hub_download

model_dir = sys.argv[1]
files = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
for name in files:
    print(f"downloading {name} -> {model_dir}")
    hf_hub_download("Qwen/Qwen3-0.6B", name, local_dir=model_dir)
print("model ready:", model_dir)
PY
