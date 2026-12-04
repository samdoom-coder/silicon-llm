#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MODEL_DIR="${1:-$ROOT/models/qwen3-8b-gguf}"
mkdir -p "$MODEL_DIR"
python3 - "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import hf_hub_download
d = sys.argv[1]
for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
    print("downloading", name)
    hf_hub_download("Qwen/Qwen3-8B", name, local_dir=d)
print("downloading Qwen3-8B-Q8_0.gguf")
hf_hub_download("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q8_0.gguf", local_dir=d)
print("model ready:", d)
PY
