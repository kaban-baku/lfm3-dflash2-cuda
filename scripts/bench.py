"""Decode speed on the bundled prompts.   python scripts/bench.py [--tokens 512] [--runs 2] [--greedy]
Sampling defaults to the model card's recommendation (temperature 0.1, top_k 50, repetition_penalty 1.1)."""
import argparse, json, os
from common import ROOT, add_model_args, add_sampling_args, load_engine, sampling

ap = argparse.ArgumentParser(); ap.add_argument("--tokens", type=int, default=512); ap.add_argument("--runs", type=int, default=2)
ap.add_argument("--no-drafter", action="store_true"); ap.add_argument("--think-budget", type=int, default=None)
add_model_args(ap); add_sampling_args(ap); a = ap.parse_args()
P = json.load(open(os.path.join(ROOT, "prompts.json"), encoding="utf-8"))
e = load_engine(a)
for r in range(a.runs):
    N = C = 0; T = 0.0
    for k, p in P.items():
        out, cyc, dt = e.generate(p, a.tokens, use_drafter=not a.no_drafter, think_budget=a.think_budget, **sampling(a)); N += len(out); C += cyc; T += dt
        print(f"  {k:11s} {len(out):5d} tokens {len(out) / dt:7.1f} tok/s {len(out) / cyc:5.2f} tok/cycle")
    print(f"run {r + 1}: {N / T:.1f} tok/s, {N / C:.2f} tok/cycle")
