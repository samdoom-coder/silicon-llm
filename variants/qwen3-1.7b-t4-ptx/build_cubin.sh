#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 - <<'PY'
import qwen17_ptx
open("qwen17.ptx", "w").write(qwen17_ptx.PTX17)
PY

ptxas -arch=sm_75 qwen17.ptx -o qwen17_sm75.cubin
ls -lh qwen17_sm75.cubin
