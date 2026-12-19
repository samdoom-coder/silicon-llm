#!/usr/bin/env bash
# Download the Muse Glimmer 1.5 30B INT4 text model + DFlash-2 assistant.
#
# Usage: scripts/download_model.sh [TARGET_DIR] [ASSISTANT_DIR]
#   TARGET_DIR     default: ${MUSE_INT4_DIR:-/root/muse-int4}
#   ASSISTANT_DIR  default: ${MUSE_ASSISTANT_DIR:-/root/muse-int4-assistant}
#   SKIP_ASSISTANT=1  download only the target weights (suffix drafter only)
set -euo pipefail

TARGET_DIR="${1:-${MUSE_INT4_DIR:-/root/muse-int4}}"
ASSISTANT_DIR="${2:-${MUSE_ASSISTANT_DIR:-/root/muse-int4-assistant}}"
mkdir -p "$TARGET_DIR" "$ASSISTANT_DIR"

python3 - "$TARGET_DIR" "$ASSISTANT_DIR" "${SKIP_ASSISTANT:-0}" <<'PY'
import sys
from huggingface_hub import hf_hub_download

target_dir, assistant_dir, skip_assistant = sys.argv[1], sys.argv[2], sys.argv[3] == "1"

# Shards 1-3 contain the 52 language-model layers + lm_head + embeddings
# (14.36 GB). Shard 4 is the vision tower and is not needed by this engine.
target_repo = "meta-models/Muse-Glimmer-1.5-30B-INT4"
target_files = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "packed_quant_config.json",
    "qat_quantization_spec.json",
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
)
for name in target_files:
    print(f"[target] {name} -> {target_dir}", flush=True)
    hf_hub_download(target_repo, name, local_dir=target_dir)

if not skip_assistant:
    assistant_repo = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"
    assistant_files = (
        "config.json",
        "model.safetensors.index.json",
        "packed_quant_config.json",
        "model.safetensors",
    )
    for name in assistant_files:
        print(f"[assistant] {name} -> {assistant_dir}", flush=True)
        hf_hub_download(assistant_repo, name, local_dir=assistant_dir)

print("target ready:", target_dir)
print("assistant ready:", assistant_dir if not skip_assistant else "(skipped)")
PY
