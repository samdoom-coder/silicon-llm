#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'PY'
import qwen34_ptx
open("qwen38.ptx", "w").write(qwen34_ptx.PTX34)
PY
ptxas -arch=sm_75 qwen38.ptx -o qwen38_sm75.cubin
ls -lh qwen38_sm75.cubin
