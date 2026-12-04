#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 - <<'PY'
import qwen35_ptx
open("qwen35.ptx", "w").write(qwen35_ptx.PTX35)
PY

ptxas -arch=sm_75 qwen35.ptx -o qwen35_sm75.cubin
ls -lh qwen35_sm75.cubin
