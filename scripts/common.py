"""Shared helpers: model paths and engine construction."""
import argparse, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MODELS = os.environ.get("LFM3TREE_MODELS", os.path.join(ROOT, "models"))


def add_model_args(ap: argparse.ArgumentParser):
    ap.add_argument("--models", default=MODELS, help="folder made by scripts/download.py")
    ap.add_argument("--context", type=int, default=32768, help="max context (tokens)")
    ap.add_argument("--nodes", type=int, default=15, help="draft-tree nodes per cycle (<= 15)")


def add_sampling_args(ap: argparse.ArgumentParser):
    """Defaults follow the LFM3 model card (temperature 0.1, top_k 50, repetition_penalty 1.1). --greedy = temperature 0."""
    ap.add_argument("--temperature", type=float, default=0.1); ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repetition-penalty", type=float, default=1.1); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--greedy", action="store_true", help="temperature 0 and no repetition penalty")


def sampling(a):
    if a.greedy: return {"temperature": 0.0, "repetition_penalty": 1.0, "top_k": a.top_k, "seed": a.seed}
    return {"temperature": a.temperature, "top_k": a.top_k, "repetition_penalty": a.repetition_penalty, "seed": a.seed}


def load_engine(args):
    import torch
    from lfm3tree import Engine
    try:
        import psutil; psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)  # a lower priority halves the speed
    except Exception:
        pass
    m = args.models
    e = Engine(os.path.join(m, "LFM3-1.7B-QAD-Q4_0.gguf"), os.path.join(m, "LFM3-1.7B"), os.path.join(m, "LFM3-1.7B-DFlash2"),
               nodes=args.nodes, max_context=args.context)
    e.capture(); e.generate("Hi", 16)  # warm-up
    torch.cuda.synchronize()
    return e
