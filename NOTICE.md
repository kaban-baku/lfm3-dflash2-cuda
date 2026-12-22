# NOTICE

## This project
MIT License (see `LICENSE`). Unofficial; not affiliated with or endorsed by Liquid AI, z-lab, Inco AI or the llama.cpp project.

## Model weights (not included)
LFM3-1.7B, LFM3-1.7B-GGUF and LFM3-1.7B-DFlash2 are published by Liquid AI under the **LFM Open License v1.0**.
This repository contains no weights; `scripts/download.py` fetches them from Hugging Face. Read and follow that license
(including its commercial-use threshold) when you use the models. "LFM" and "Liquid" are names of Liquid AI.

## llama.cpp / ggml (MIT License)
- The `gguf` Python package (part of the llama.cpp project; MIT License, "Copyright (c) 2023 Georgi Gerganov") is
  used as a dependency to read the GGUF file. It is installed from PyPI and not bundled here.
- How the LFM3 and DFlash2 graphs are assembled (layer order, tensor names, the drafter's inputs) was worked out by
  reading Liquid AI's model cards / config files and llama.cpp's LFM3 and DFlash2 implementation (MIT License,
  the ggml authors). The Python and CUDA code here is newly written; no llama.cpp source code is copied.
- The Q4_0 dequantization follows the ggml Q4_0 block format (32 weights, one FP16 scale).
- Speed and accuracy were compared against llama.cpp's `llama-server` / `llama-perplexity` (build b13591).

## DFlash / DFlash 2
The drafting method was developed by z-lab / Inco AI:
- "DFlash: Block Diffusion for Flash Speculative Decoding", https://arxiv.org/abs/2602.06036
- "DFlash 2: Keep Drafting Parallel", Inco AI, 2026, https://inco.ai/blog/dflash2/
- Reference code: https://github.com/z-lab/dflash (not used or bundled here)

LFM3-DFlash2, the drafter this engine runs, is Liquid AI's DFlash 2 drafter for LFM3.

## lfm3-metal
The draft-tree ("Tree DFlash2") decoding follows the approach described for the Mac-only lfm3-metal engine.
lfm3-metal publishes no license, so none of its code is used; this is an independent implementation for CUDA.

## Python dependencies
PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause), safetensors / tokenizers / huggingface_hub (Apache-2.0),
Jinja2 (BSD-3-Clause), psutil (BSD-3-Clause). Each keeps its own license.
