"""OpenAI-compatible server (one request at a time, greedy only).
   python scripts/server.py [--port 8094] [--host 127.0.0.1] [--think-budget N] [--loop-guard]
   POST /v1/chat/completions {messages, max_tokens, stream, think_budget?, loop_guard?}   GET /v1/models   GET /health
Sampling: temperature, top_k (<= 64), repetition_penalty (or repeat_penalty), seed. Unset values use the model card's
recommendation (temperature 0.1, top_k 50, repetition_penalty 1.1) or the --temperature etc. given at start-up.
top_p / min_p are not supported and are ignored."""
import argparse, json, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from common import add_model_args, add_sampling_args, load_engine, sampling

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8094); ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--think-budget", type=int, default=None, help="default thinking budget (tokens)")
ap.add_argument("--loop-guard", action="store_true", help="close looping thinking / stop a looping answer by default")
add_model_args(ap); add_sampling_args(ap); args = ap.parse_args()
DEF = sampling(args)
E = load_engine(args); LOCK = threading.Lock(); MODEL = "lfm3-1.7b-dflash2-tree"


class Gone(Exception):
    pass


def split_think(text):
    if "</think>" in text:
        a, b = text.split("</think>", 1); return a.strip(), b.strip()
    return None, text


def finish_reason():
    return "stop" if E.finish in ("stop", "loop") else "length"


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a): pass

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/health"): return self._json(200, {"status": "ok", "model": MODEL})
        if self.path.startswith("/v1/models"): return self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"): return self._json(404, {"error": "not found"})
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        msgs = req.get("messages", []); mx = int(req.get("max_tokens") or req.get("max_completion_tokens") or 1024)
        kw = {"think_budget": req.get("think_budget", args.think_budget), "loop_guard": bool(req.get("loop_guard", args.loop_guard)),
              "temperature": float(req["temperature"]) if req.get("temperature") is not None else DEF["temperature"],
              "top_k": min(64, int(req.get("top_k") or DEF["top_k"])),
              "repetition_penalty": float(req.get("repetition_penalty") or req.get("repeat_penalty") or DEF["repetition_penalty"]),
              "seed": req.get("seed", DEF["seed"])}
        stream = bool(req.get("stream")); rid = "chatcmpl-" + uuid.uuid4().hex[:12]; created = int(time.time())
        with LOCK:
            ids = E.encode(msgs)
            if len(ids) + mx + 64 >= E.lmax: return self._json(400, {"error": f"prompt {len(ids)} + max_tokens exceeds context {E.lmax}"})

            def tail(out, cyc, dt):
                return {"usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)},
                        "timings": {"prompt_n": len(ids), "prompt_ms": E.prefill_s * 1000, "predicted_n": len(out), "predicted_ms": dt * 1000,
                                    "predicted_per_second": len(out) / dt if dt else 0, "tokens_per_cycle": len(out) / max(cyc, 1),
                                    "finish": E.finish, "forced_close": E.forced_close}}
            if not stream:
                out, cyc, dt = E.generate(None, mx, ids=ids, **kw)
                text = E.tok.decode([t for t in out if t != E.eos]); think, content = split_think(text)
                msg = {"role": "assistant", "content": content}
                if think is not None: msg["reasoning_content"] = think
                return self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL,
                                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason()}], **tail(out, cyc, dt)})
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close"); self.end_headers()
            st = {"toks": [], "sent": ""}

            def emit(new):
                st["toks"] += new; txt = E.tok.decode(st["toks"])
                if txt.endswith("�"): return  # wait for the rest of a multi-byte character
                delta = txt[len(st["sent"]):]; st["sent"] = txt
                if delta:
                    ch = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                          "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]}
                    try:
                        self.wfile.write(b"data: " + json.dumps(ch, ensure_ascii=False).encode() + b"\n\n"); self.wfile.flush()
                    except OSError:
                        raise Gone()
            try:
                out, cyc, dt = E.generate(None, mx, ids=ids, stream=emit, **kw)
            except Gone:
                self.close_connection = True; return
            fin = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason()}], **tail(out, cyc, dt)}
            self.wfile.write(b"data: " + json.dumps(fin).encode() + b"\n\ndata: [DONE]\n\n"); self.wfile.flush()
            self.close_connection = True


print(f"listening on http://{args.host}:{args.port}  (context {E.lmax})", flush=True)
ThreadingHTTPServer((args.host, args.port), H).serve_forever()
