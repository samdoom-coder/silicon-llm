#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 - <<'PY'
import smollm3_ptx
open("smollm3.ptx", "w").write(smollm3_ptx.PTXSM)
PY

ptxas -arch=sm_75 smollm3.ptx -o smollm3_sm75.cubin
ls -lh smollm3_sm75.cubin
