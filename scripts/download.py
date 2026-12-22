"""Download the model files from Hugging Face (LFM Open License v1.0; read it before use).
   python scripts/download.py [--models DIR]      about 2.3 GB"""
import argparse, os
from huggingface_hub import hf_hub_download
from common import MODELS

ap = argparse.ArgumentParser(); ap.add_argument("--models", default=MODELS); a = ap.parse_args()
FILES = {
    "LiquidAI/LFM3-1.7B-GGUF": ("", ["LFM3-1.7B-QAD-Q4_0.gguf"]),
    "LiquidAI/LFM3-1.7B": ("LFM3-1.7B", ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"]),
    "LiquidAI/LFM3-1.7B-DFlash2": ("LFM3-1.7B-DFlash2", ["config.json", "model.safetensors"]),
}
for repo, (sub, files) in FILES.items():
    for f in files:
        try:
            p = hf_hub_download(repo, f, local_dir=os.path.join(a.models, sub))
            print("ok ", p)
        except Exception as ex:  # LICENSE may not exist under that name
            print("skip", repo, f, type(ex).__name__)
