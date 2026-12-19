#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 - <<'PY'
import int4_ptx
open("muse_int4.ptx", "w").write(int4_ptx.PTX_SRC)
PY

ptxas -arch=sm_86 muse_int4.ptx -o muse_int4_sm86.cubin
ls -lh muse_int4_sm86.cubin
