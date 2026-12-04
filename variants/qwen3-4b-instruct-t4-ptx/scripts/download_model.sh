#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MODEL_DIR="${1:-$ROOT/models/qwen3-4b-instruct-2507}"
mkdir -p "$MODEL_DIR"

python3 - "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import hf_hub_download

model_dir = sys.argv[1]
files = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
)
for name in files:
    print(f"downloading {name} -> {model_dir}")
    hf_hub_download("Qwen/Qwen3-4B-Instruct-2507", name, local_dir=model_dir)
print("model ready:", model_dir)
PY
