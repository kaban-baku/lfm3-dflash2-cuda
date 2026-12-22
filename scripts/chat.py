"""Generate one answer.   python scripts/chat.py "your question" [--max 1024] [--think-budget N] [--loop-guard] [--greedy]
Sampling defaults to the model card's recommendation (temperature 0.1, top_k 50, repetition_penalty 1.1)."""
import argparse, sys
from common import add_model_args, add_sampling_args, load_engine, sampling

ap = argparse.ArgumentParser(); ap.add_argument("prompt"); ap.add_argument("--max", type=int, default=1024)
ap.add_argument("--think-budget", type=int, default=None); ap.add_argument("--loop-guard", action="store_true")
add_model_args(ap); add_sampling_args(ap); a = ap.parse_args()
e = load_engine(a); st = {"t": [], "s": ""}


def show(new):
    st["t"] += new; txt = e.tok.decode(st["t"])
    if txt.endswith("�"): return
    sys.stdout.write(txt[len(st["s"]):]); sys.stdout.flush(); st["s"] = txt


out, cyc, dt = e.generate(a.prompt, a.max, stream=show, think_budget=a.think_budget, loop_guard=a.loop_guard, **sampling(a))
print(f"\n\n[{len(out)} tokens, {len(out) / dt:.1f} tok/s, {len(out) / max(cyc, 1):.2f} tok/cycle, "
      f"prefill {e.prompt_n} tokens {e.prefill_s * 1000:.0f} ms, finish={e.finish}, forced_close={e.forced_close}]")
