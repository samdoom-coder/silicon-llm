#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 - <<'PY'
import t4ptx
open("qwen06.ptx", "w").write(t4ptx.PTX_SRC)
PY

ptxas -arch=sm_75 qwen06.ptx -o qwen06_sm75.cubin
ls -lh qwen06_sm75.cubin
