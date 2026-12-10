#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 - <<'PY'
import mistral_ptx
open("mistral.ptx", "w").write(mistral_ptx.PTXM7)
PY

ptxas -arch=sm_75 mistral.ptx -o mistral_sm75.cubin
ls -lh mistral_sm75.cubin
