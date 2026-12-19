#!/usr/bin/env bash
# Start (or restart) the Muse Glimmer Stage 4 OpenAI-compatible HTTP server.
#
# Usage: scripts/serve.sh [PORT] [MAX_SEQ] [REASONING_EFFORT]
#   defaults: PORT=8080, MAX_SEQ=8192, REASONING_EFFORT=low
#   env: HOST (127.0.0.1), LOG (/tmp/muse_server.log),
#        MUSE_INT4_DIR, MUSE_ASSISTANT_DIR, MUSE_DFLASH_A16
# Waits for GET /health before returning; prints log tail on failure.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-${PORT:-8080}}"
MAX_SEQ="${2:-${MAX_SEQ:-8192}}"
EFFORT="${3:-${EFFORT:-low}}"
HOST="${HOST:-127.0.0.1}"
LOG="${LOG:-/tmp/muse_server.log}"
MODEL_DIR="${MUSE_INT4_DIR:-/root/muse-int4}"
ASSISTANT_DIR="${MUSE_ASSISTANT_DIR:-/root/muse-int4-assistant}"

if [ ! -f "$MODEL_DIR/model.safetensors.index.json" ] || [ ! -f "$MODEL_DIR/tokenizer.json" ]; then
  echo "error: target weights not found in $MODEL_DIR" >&2
  echo "run: $HERE/scripts/download_model.sh" >&2
  exit 1
fi
if [ ! -f "$ASSISTANT_DIR/model.safetensors" ]; then
  echo "warning: assistant weights not found in $ASSISTANT_DIR;" \
       "starting without DFlash (suffix drafter only)" >&2
fi

cd "$HERE"
if pgrep -f "[s]erve_muse.py" >/dev/null; then
  echo "stopping previous serve_muse.py..."
  pkill -f "[s]erve_muse.py" || true
  sleep 2
fi
mkdir -p "$(dirname "$LOG")"
setsid nohup python3 -u serve_muse.py --host "$HOST" --port "$PORT" \
  --max-seq "$MAX_SEQ" --reasoning-effort "$EFFORT" > "$LOG" 2>&1 < /dev/null &

HEALTH="$(mktemp)"
trap 'rm -f "$HEALTH"' EXIT
for _ in $(seq 1 60); do
  if curl -fsS -m 2 "http://127.0.0.1:$PORT/health" > "$HEALTH" 2>/dev/null; then
    cat "$HEALTH"; echo
    echo "Muse Glimmer server ready: http://$HOST:$PORT (log: $LOG)"
    echo "Browser UI via SSH tunnel: ssh -N -L $PORT:127.0.0.1:$PORT <user>@<gpu-host> -p <ssh-port>"
    exit 0
  fi
  if ! pgrep -f "[s]erve_muse.py" >/dev/null; then
    break
  fi
  sleep 1
done
echo "error: server did not become healthy; last log lines:" >&2
tail -25 "$LOG" >&2 || true
exit 1
