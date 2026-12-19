#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP server + browser chat page for the
Stage 4 silicon-llm Muse Glimmer engine (MMA prefill + DFlash-2 speculative
decoding; falls back to suffix drafting if the assistant weights are absent).

Endpoints:
  GET  /                      tiny chat web page
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   OpenAI-style (messages, max_tokens, temperature,
                              reasoning_effort); greedy uses DFlash-2
                              speculation when assistant weights are loaded
                              (suffix fallback otherwise), host sampling for
                              temperature > 0
  POST /v1/completions        raw prompt completion (no chat template)

Single-request server (generation serialized by a lock). Greedy decoding
(--temperature 0) uses Engine.greedy_dflash (5-layer INT4 assistant drafter,
block-16 proposals, 16-token target verification) when assistant weights are
loaded, otherwise the zero-model suffix drafter. Bind to 127.0.0.1 unless you
add `--host`.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from tokenizers import Tokenizer

from muse_model import (
    Engine, MODEL_DIR, BOS_ID, EOS_ID, VOCAB,
    OUTPUT_MULTIPLIER, FINAL_LOGIT_SOFTCAP,
)
from run_muse import render_chat, ChatParser, sample_token, TOK_EOT

HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Muse Glimmer 1.5 — silicon-llm PTX + DFlash-2</title>
<style>
body{font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;background:#0f1117;color:#e6e8ee}
#log{display:flex;flex-direction:column;gap:10px;min-height:50vh}
.msg{padding:10px 14px;border-radius:12px;white-space:pre-wrap;line-height:1.45}
.user{background:#1d2433;align-self:flex-end;max-width:80%}
.bot{background:#182235;border:1px solid #26324a}
.think{color:#8b94a8;font-size:12.5px;white-space:pre-wrap;border-left:2px solid #33405c;padding-left:8px;margin-bottom:6px}
#row{display:flex;gap:8px;margin-top:12px}
#prompt{flex:1;background:#121826;color:#e6e8ee;border:1px solid #2a3550;border-radius:10px;padding:10px;font:inherit}
button{background:#3b6ef6;color:#fff;border:0;border-radius:10px;padding:10px 18px;font:inherit;cursor:pointer}
button:disabled{opacity:.5}
#meta{color:#8b94a8;font-size:12px;margin-top:8px;white-space:pre}
select,input{background:#121826;color:#e6e8ee;border:1px solid #2a3550;border-radius:8px;padding:6px}
</style></head><body>
<h2>Muse Glimmer 1.5 30B · silicon-llm PTX engine + DFlash-2</h2>
<div id="ctrl">Reasoning:
<select id="effort"><option>low</option><option>medium</option><option>high</option><option>xhigh</option></select>
 max tokens: <input id="maxTok" type="number" value="512" min="8" max="4096" style="width:80px">
 <label><input type="checkbox" id="spec" checked> DFlash-2 speculative decode</label></div>
<div id="log"></div>
<div id="row"><textarea id="prompt" rows="2" placeholder="Ask something..."></textarea>
<button id="send">Send</button></div>
<div id="meta"></div>
<script>
const log=document.getElementById('log'), meta=document.getElementById('meta');
const hist=[];
function add(role,text,think){const w=document.createElement('div');w.className='msg '+role;
 if(think){const t=document.createElement('div');t.className='think';t.textContent='thinking: '+think;w.appendChild(t);}
 const b=document.createElement('div');b.textContent=text;w.appendChild(b);log.appendChild(w);window.scrollTo(0,document.body.scrollHeight);return w;}
async function send(){
 const p=document.getElementById('prompt').value.trim(); if(!p) return;
 document.getElementById('prompt').value=''; add('user',p); hist.push({role:'user',content:p});
 const btn=document.getElementById('send'); btn.disabled=true; meta.textContent='generating...';
 const w=add('bot','...');
 try{
  const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({model:'muse-glimmer-1.5',messages:hist,max_tokens:+document.getElementById('maxTok').value,
    temperature:0,reasoning_effort:document.getElementById('effort').value,spec:document.getElementById('spec').checked})});
  const j=await r.json();
  if(j.error){w.lastChild.textContent='ERROR: '+JSON.stringify(j.error);}
  else{const m=j.choices[0].message; w.innerHTML='';
   if(m.reasoning_content){const t=document.createElement('div');t.className='think';t.textContent='thinking: '+m.reasoning_content;w.appendChild(t);}
   const b=document.createElement('div');b.textContent=m.content;w.appendChild(b);
   hist.push({role:'assistant',content:m.content});
   const t=j.timings||{}; meta.textContent=`prefill ${t.prefill_tok_s?.toFixed(0)||'?'} tok/s · decode ${t.decode_tok_s?.toFixed(1)||'?'} tok/s · ${j.usage.completion_tokens} tok`+(t.mode?` · ${t.mode}`:'')+(t.acceptance!==null&&t.acceptance!==undefined?` · draft acc ${(t.acceptance*100).toFixed(0)}%`:'')+(t.emitted_per_round?` · ${t.emitted_per_round.toFixed(1)} tok/round`:'');
  }
 }catch(e){w.lastChild.textContent='ERROR: '+e;}
 btn.disabled=false;
}
document.getElementById('send').onclick=send;
document.getElementById('prompt').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});
</script></body></html>"""


class State:
    eng = None
    tok = None
    lock = threading.Lock()
    default_effort = "low"
    use_spec = True
    max_new_cap = 4096


def content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") in ("text", "input_text", "output_text"):
                    out.append(str(part.get("text", "")))
            elif isinstance(part, str):
                out.append(part)
        return "\n".join(out)
    return str(content or "")


def generate_chat(req):
    messages = []
    for m in req.get("messages") or []:
        role = m.get("role")
        if role not in ("system", "developer", "user", "assistant"):
            continue
        messages.append({"role": role, "content": content_text(m.get("content"))})
    if not messages:
        return None, 400, {"error": {"message": "messages required"}}
    effort = req.get("reasoning_effort") or req.get("reasoning_effort", None) or State.default_effort
    if effort not in ("low", "medium", "high", "xhigh"):
        effort = State.default_effort
    max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or 512)
    max_new = max(1, min(max_new, State.max_new_cap))
    temperature = float(req.get("temperature") if req.get("temperature") is not None else 0.0)
    top_k = int(req.get("top_k") or 64)
    top_p = float(req.get("top_p") if req.get("top_p") is not None else 0.95)
    min_p = float(req.get("min_p") if req.get("min_p") is not None else 0.05)
    seed = int(req.get("seed") or 0)
    want_spec = bool(req.get("spec", State.use_spec)) and temperature <= 0

    eng = State.eng
    tok = State.tok
    prompt_text = render_chat(messages, reasoning_effort=effort)
    ids = tok.encode(prompt_text, add_special_tokens=False).ids
    if len(ids) + max_new > eng.max_seq:
        max_new = eng.max_seq - len(ids)
        if max_new <= 0:
            return None, 400, {"error": {"message": "prompt exceeds context window"}}

    t0 = time.perf_counter()
    mode = "batch1"
    rounds = None
    acceptance = None
    emitted_per_round = None
    if temperature <= 0:
        if want_spec and getattr(eng, "draft_enabled", False):
            out_ids = eng.greedy_dflash(ids, max_new=max_new,
                                        stop_ids=(EOS_ID, TOK_EOT))
            st = eng.last_spec_stats
            decode_s = st["seconds"]
            acceptance = st["acceptance"]
            rounds = st["rounds"]
            emitted_per_round = (len(out_ids) / rounds) if rounds else None
            mode = "dflash"
        elif want_spec:
            out_ids = eng.greedy_spec(ids, max_new=max_new, draft_k=8,
                                      stop_ids=(EOS_ID, TOK_EOT))
            st = eng.last_spec_stats
            decode_s = st["seconds"]
            acceptance = st["acceptance"]
            rounds = st["rounds"]
            emitted_per_round = (len(out_ids) / rounds) if rounds else None
            mode = "suffix"
        else:
            eng.prefill(ids, mma=True)
            pos = len(ids)
            out_ids = []
            t1 = time.perf_counter()
            nxt = eng.next_token_fast()
            for j in range(max_new):
                out_ids.append(nxt)
                if nxt in (EOS_ID, TOK_EOT) or j == max_new - 1:
                    break
                if pos >= eng.max_seq:
                    break
                eng.step(nxt, pos)
                pos += 1
                nxt = eng.next_token_fast()
            decode_s = time.perf_counter() - t1
            st = {}
    else:
        eng.prefill(ids, mma=True)
        rng = np.random.default_rng(seed)
        pos = len(ids)
        out_ids = []
        t1 = time.perf_counter()
        for j in range(max_new):
            logits = eng.final_logits()
            nxt = sample_token(logits, rng, temperature, top_k, top_p, min_p)
            out_ids.append(nxt)
            if nxt in (EOS_ID, TOK_EOT) or j == max_new - 1:
                break
            if pos >= eng.max_seq:
                break
            eng.step(nxt, pos)
            pos += 1
        decode_s = time.perf_counter() - t1
        st = {}
        acceptance = None
    total_s = time.perf_counter() - t0
    prefill_s = max(total_s - decode_s, 1e-6)

    parser = ChatParser(tok)
    for t in out_ids:
        parser.feed(t)
        if parser.done:
            break
    if not parser.done and parser.recipient is not None and parser.cur:
        tail = tok.decode(parser.cur, skip_special_tokens=False)
        if parser.recipient == "self":
            parser.reasoning.append(tail)
        elif parser.recipient in ("user", "commentary"):
            parser.content.append(tail)
    reasoning = "".join(parser.reasoning).strip()
    content = "".join(parser.content).strip()
    if not content and not reasoning:
        content = tok.decode(out_ids, skip_special_tokens=True).strip()
    finish = "stop" if parser.done or (out_ids and out_ids[-1] in (EOS_ID, TOK_EOT)) else "length"
    timings = {
        "prefill_tok_s": len(ids) / prefill_s,
        "decode_tok_s": len(out_ids) / max(decode_s, 1e-9),
        "prefill_tokens": len(ids),
        "completion_tokens": len(out_ids),
        "spec": want_spec,
        "mode": mode,
        "rounds": rounds if rounds is not None else st.get("rounds"),
        "acceptance": acceptance,
        "emitted_per_round": emitted_per_round,
        "total_s": total_s,
    }
    resp = {
        "id": f"chatcmpl-{int(time.time()*1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "muse-glimmer-1.5",
        "choices": [{
            "index": 0,
            "finish_reason": finish,
            "message": {
                "role": "assistant",
                "content": content,
                "reasoning_content": reasoning,
            },
        }],
        "usage": {
            "prompt_tokens": len(ids),
            "completion_tokens": len(out_ids),
            "total_tokens": len(ids) + len(out_ids),
        },
        "timings": timings,
    }
    return resp, 200, None


def generate_raw(req):
    """Raw text completion (no chat template) - lets repetitive/code prompts use
    the suffix drafter at full speed (e.g. 140+ tok/s on loop prompts)."""
    prompt = req.get("prompt") or ""
    if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""
    max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or 128)
    max_new = max(1, min(max_new, State.max_new_cap))
    temperature = float(req.get("temperature") if req.get("temperature") is not None else 0.0)
    tok = State.tok
    eng = State.eng
    ids = [BOS_ID] + tok.encode(str(prompt), add_special_tokens=False).ids
    if len(ids) + max_new > eng.max_seq:
        max_new = eng.max_seq - len(ids)
        if max_new <= 0:
            return None, 400, {"error": {"message": "prompt exceeds context window"}}
    t0 = time.perf_counter()
    mode = "batch1"
    rounds = None
    acceptance = None
    emitted_per_round = None
    if temperature <= 0:
        want_spec = bool(req.get("spec", State.use_spec))
        if want_spec and getattr(eng, "draft_enabled", False):
            out_ids = eng.greedy_dflash(ids, max_new=max_new, stop_ids=(EOS_ID,))
            st = eng.last_spec_stats
            decode_s = st["seconds"]
            acceptance = st["acceptance"]
            rounds = st["rounds"]
            emitted_per_round = (len(out_ids) / rounds) if rounds else None
            mode = "dflash"
        elif want_spec:
            out_ids = eng.greedy_spec(ids, max_new=max_new, draft_k=8, stop_ids=(EOS_ID,))
            st = eng.last_spec_stats
            decode_s = st["seconds"]
            acceptance = st["acceptance"]
            rounds = st["rounds"]
            emitted_per_round = (len(out_ids) / rounds) if rounds else None
            mode = "suffix"
        else:
            eng.prefill(ids, mma=True)
            pos = len(ids); out_ids = []
            t1 = time.perf_counter()
            nxt = eng.next_token_fast()
            for j in range(max_new):
                out_ids.append(nxt)
                if nxt == EOS_ID or j == max_new - 1:
                    break
                eng.step(nxt, pos); pos += 1
                nxt = eng.next_token_fast()
            decode_s = time.perf_counter() - t1
            st = {}
    else:
        eng.prefill(ids, mma=True)
        rng = np.random.default_rng(int(req.get("seed") or 0))
        pos = len(ids); out_ids = []
        t1 = time.perf_counter()
        for j in range(max_new):
            logits = eng.final_logits()
            nxt = sample_token(logits, rng, temperature,
                               int(req.get("top_k") or 64),
                               float(req.get("top_p") if req.get("top_p") is not None else 0.95),
                               float(req.get("min_p") if req.get("min_p") is not None else 0.05))
            out_ids.append(nxt)
            if nxt == EOS_ID or j == max_new - 1:
                break
            eng.step(nxt, pos); pos += 1
        decode_s = time.perf_counter() - t1
        st = {}; acceptance = None
    total_s = time.perf_counter() - t0
    prefill_s = max(total_s - decode_s, 1e-6)
    fin = "stop" if out_ids and out_ids[-1] == EOS_ID else "length"
    timings = {"prefill_tok_s": len(ids) / prefill_s,
               "decode_tok_s": len(out_ids) / max(decode_s, 1e-9),
               "prefill_tokens": len(ids), "completion_tokens": len(out_ids),
               "spec": temperature <= 0 and bool(req.get("spec", State.use_spec)),
               "mode": mode,
               "rounds": rounds if rounds is not None else st.get("rounds"),
               "acceptance": acceptance,
               "emitted_per_round": emitted_per_round,
               "total_s": total_s}
    return {"id": f"cmpl-{int(time.time()*1000)}", "object": "text_completion",
            "created": int(time.time()), "model": "muse-glimmer-1.5",
            "choices": [{"text": tok.decode(out_ids, skip_special_tokens=False),
                         "finish_reason": fin, "index": 0}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out_ids),
                      "total_tokens": len(ids) + len(out_ids)},
            "timings": timings}, 200, None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[http] " + (fmt % args) + "\n")

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError):
            pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, HTML, "text/html; charset=utf-8")
        if self.path == "/health":
            return self._send(200, {"status": "ok", "engine": "silicon-llm-ptx",
                                    "model": "muse-glimmer-1.5",
                                    "draft": bool(getattr(State.eng, "draft_enabled", False)),
                                    "busy": State.lock.locked()})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{
                "id": "muse-glimmer-1.5", "object": "model",
                "created": int(time.time()), "owned_by": "silicon-llm"}]})
        return self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self._send(404, {"error": {"message": "not found"}})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 4 * 1024 * 1024:
                raise ValueError("bad content length")
            req = json.loads(self.rfile.read(n))
        except Exception as e:
            return self._send(400, {"error": {"message": f"bad JSON: {e}"}})
        if not State.lock.acquire(blocking=False):
            return self._send(409, {"error": {"message": "busy: a generation is already running"}})
        try:
            # CUDA driver contexts are per-thread: bind the engine's primary
            # context on this HTTP worker thread before any kernel launches.
            from int4_ptx import _init_libcu
            _init_libcu().cuCtxSetCurrent(State.eng.g.ctx)
            if self.path == "/v1/completions":
                resp, code, err = generate_raw(req)
            else:
                resp, code, err = generate_chat(req)
            if err is not None:
                return self._send(code, err)
            t = resp["timings"]
            print(f"[gen] prompt={t['prefill_tokens']} out={t['completion_tokens']} "
                  f"prefill={t['prefill_tok_s']:.0f} tok/s decode={t['decode_tok_s']:.1f} tok/s "
                  f"mode={t.get('mode')} spec={t['spec']} acc={t['acceptance']} "
                  f"rounds={t.get('rounds')} total={t['total_s']:.2f}s", flush=True)
            return self._send(200, resp)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"}})
        finally:
            State.lock.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--reasoning-effort", default="low",
                    choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--no-spec", action="store_true")
    args = ap.parse_args()

    State.default_effort = args.reasoning_effort
    State.use_spec = not args.no_spec
    State.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    print("loading Muse Glimmer PTX engine (MMA prefill, DFlash-2 decode)...", flush=True)
    State.eng = Engine(max_seq=args.max_seq, verbose=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port}  (max_seq={args.max_seq}, "
          f"reasoning_effort={args.reasoning_effort}, spec={State.use_spec}, "
          f"draft={bool(getattr(State.eng, 'draft_enabled', False))})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
