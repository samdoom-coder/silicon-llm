#!/usr/bin/env python3
"""SmolLM3-3B PTX chat server: serves the web UI and streams tokens from
the hand-written PTX engine over SSE (POST /chat).

    python3 server.py [port]          # default 8000, binds 127.0.0.1

For a public link, tunnel it, e.g.:
    cloudflared tunnel --url http://127.0.0.1:8000
"""
import ctypes
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import t4ptx  # noqa: E402
from smollm3_model import Engine, load_tokenizer, EOS  # noqa: E402

HOST = "127.0.0.1"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
MAX_SEQ = 2048
INDEX_HTML = Path(__file__).with_name("index.html")

print("loading tokenizer + PTX engine (warm Q8 cache) ...", flush=True)
TOK = load_tokenizer()
ENG = Engine(device=0, max_seq=MAX_SEQ)
print(f"engine ready on {ENG.g.name}", flush=True)

gen_lock = threading.Lock()
cancel_event = threading.Event()

# Single active conversation's KV-cache state (the engine has one KV cache).
# length = tokens already in the cache; tail = generated token ids from the
# last reply that were never fed through step() (replay them next turn).
STATE = {"session": None, "system": None, "length": 0, "tail": []}


def build_prompt(message, system="", history=None):
    """Full multi-turn chat prompt: system (optional), then every completed
    user/assistant turn, then the new user turn and generation prompt."""
    parts = []
    if system.strip():
        parts.append(f"<|im_start|>system\n{system.strip()}<|im_end|>\n")
    for turn in history or []:
        role, content = turn["role"], turn["content"]
        if role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        else:  # assistant turns were generated after the empty think block
            parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n{content}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{message}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n")
    return "".join(parts)


def encode_prompt(message, system, history):
    """Tokenize the full conversation, dropping oldest history turns until
    it fits the context with room left to generate."""
    budget = MAX_SEQ - 1 - 256  # always leave >=256 tokens of generation room
    hist = list(history or [])
    while True:
        ids = TOK.encode(build_prompt(message, system, hist), add_special_tokens=False).ids
        if len(ids) <= budget or not hist:
            return ids
        hist = hist[2:] if len(hist) >= 2 else hist[1:]


def generate(message, system, max_tokens, emit, history=None, session_id=""):
    """Run one greedy generation, emitting SSE events via emit(name, data).

    If this session already has KV state, only the new suffix tokens are
    prefilled (previous reply's unfed tail + <|im_end|> + the new user
    turn) at their absolute positions -- no full-history re-encode.
    Otherwise the full conversation from `history` is encoded from pos 0.
    """
    global STATE
    # The CUDA context was created on the main thread; make it current on
    # this worker thread before launching any kernels.
    t4ptx._libcu.cuCtxSetCurrent(ctypes.c_void_p(ENG.g.ctx.value))

    ids, pos0, incremental = [], 0, False
    if session_id and STATE["session"] == session_id and STATE["system"] == system \
            and STATE["length"] > 0:
        suffix_text = ("<|im_end|>\n"
                       f"<|im_start|>user\n{message}<|im_end|>\n"
                       "<|im_start|>assistant\n<think>\n\n</think>\n")
        suffix = list(STATE["tail"]) + TOK.encode(suffix_text, add_special_tokens=False).ids
        if STATE["length"] + len(suffix) + 256 < MAX_SEQ:
            ids, pos0, incremental = suffix, STATE["length"], True
    if not incremental:
        ids, pos0 = encode_prompt(message, system, history), 0

    if not ids:
        emit("error", {"message": "empty prompt"})
        return
    if pos0 + len(ids) >= MAX_SEQ - 1:
        emit("error", {"message": f"prompt too long ({pos0 + len(ids)} tokens, max {MAX_SEQ})"})
        return
    max_tokens = max(1, min(int(max_tokens or 256), 1024, MAX_SEQ - (pos0 + len(ids)) - 1))

    t0 = time.perf_counter()
    ENG.prefill(ids, pos0=pos0)
    fed = pos0 + len(ids)  # tokens now resident in the KV cache
    nxt = ENG.argmax()
    emit("meta", {"prompt_tokens": fed, "prefill_tokens": len(ids),
                  "incremental": incremental, "ttft_s": round(time.perf_counter() - t0, 3)})

    out, sent = [], ""
    pos, steps = fed, 0
    t0 = time.perf_counter()
    stopped = False
    while nxt != EOS and len(out) < max_tokens and not cancel_event.is_set():
        out.append(nxt)
        text = TOK.decode(out)
        delta = text[len(sent):]
        sent = text
        if delta:
            emit("token", {"text": delta, "tokens": len(out)})
        if len(out) >= max_tokens:
            break
        ENG.step(nxt, pos, want_logits=True)
        pos += 1
        steps += 1
        nxt = ENG.argmax()
    if cancel_event.is_set():
        stopped = True
    dec = time.perf_counter() - t0
    # Record KV state for the next incremental turn: tokens stepped into
    # the cache plus any generated tail tokens not yet fed (out[steps:]).
    STATE = {"session": session_id, "system": system,
             "length": fed + steps, "tail": out[steps:]}
    emit("done", {
        "tokens": len(out),
        "decode_steps": steps,
        "decode_s": round(dec, 3),
        "tok_s": round(steps / dec, 1) if steps and dec > 0 else 0.0,
        "stopped": stopped,
        "eos": nxt == EOS and not stopped,
    })


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # close-per-response suits SSE streaming here

    def log_message(self, fmt, *args):
        print(f"{self.command} {self.path} {fmt % args}", flush=True)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = INDEX_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            self._json({"ok": True, "model": "SmolLM3-3B Q8_0 PTX",
                        "gpu": ENG.g.name, "busy": gen_lock.locked()})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path == "/stop":
            cancel_event.set()
            self._json({"ok": True})
            return
        if self.path != "/chat":
            self._json({"error": "not found"}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self._json({"error": "bad JSON"}, 400)
            return
        message = str(req.get("message") or "").strip()
        if not message:
            self._json({"error": "empty message"}, 400)
            return
        if not gen_lock.acquire(blocking=False):
            self._json({"error": "busy: a generation is already running"}, 409)
            return
        cancel_event.clear()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def emit(name, data):
                try:
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionError):
                    cancel_event.set()
                    raise

            history = []
            for turn in (req.get("history") or [])[-100:]:
                if isinstance(turn, dict) and turn.get("role") in ("user", "assistant"):
                    history.append({"role": turn["role"],
                                    "content": str(turn.get("content") or "")[:8000]})
            try:
                generate(message, str(req.get("system") or ""), req.get("max_tokens"),
                         emit, history, str(req.get("session_id") or "")[:64])
            except (BrokenPipeError, ConnectionError):
                pass
            except Exception as e:  # keep the stream protocol on engine errors
                try:
                    emit("error", {"message": f"{type(e).__name__}: {e}"})
                except Exception:
                    pass
        finally:
            gen_lock.release()


if __name__ == "__main__":
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"serving http://{HOST}:{PORT}  (Ctrl-C to stop)", flush=True)
    srv.serve_forever()
