"""Teacher-forced agreement with llama.cpp: feed llama-server's greedy output and count how often this engine's
argmax picks the same next token.   python scripts/check_llama.py --server http://127.0.0.1:8080 [--tokens 600]
Start llama-server with the same GGUF first (llama-server -m LFM3-1.7B-QAD-Q4_0.gguf -c 32768)."""
import argparse, json, os, urllib.request
from common import ROOT, add_model_args, load_engine
from lfm3tree import LFM3Tokenizer

ap = argparse.ArgumentParser(); ap.add_argument("--server", default="http://127.0.0.1:8080"); ap.add_argument("--tokens", type=int, default=600)
add_model_args(ap); a = ap.parse_args()
P = json.load(open(os.path.join(ROOT, "prompts.json"), encoding="utf-8"))
tok = LFM3Tokenizer(os.path.join(a.models, "LFM3-1.7B")); refs = {}
for k, p in P.items():  # ask llama.cpp first, then load this engine (both may not fit in 8 GB at once)
    body = {"prompt": tok.encode_chat([{"role": "user", "content": p}]), "n_predict": a.tokens, "temperature": 0, "top_k": 1,
            "repeat_penalty": 1.0, "cache_prompt": False}
    req = urllib.request.Request(a.server + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    refs[k] = json.load(urllib.request.urlopen(req))["content"]
print("got llama.cpp outputs; you may stop llama-server now")
e = load_engine(a); A = T = 0
for k, p in P.items():
    ids = e.tok.encode(refs[k])[:a.tokens]; ag, t, bad = e.teacher_forced(p, ids); A += ag; T += t
    print(f"  {k:11s} {ag}/{t}  largest margin at a disagreement {max(bad) if bad else 0:.3f}")
print(f"agreement {A}/{T} = {100 * A / T:.2f}%  (disagreements with a small logit margin are rounding ties)")
