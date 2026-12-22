"""Unofficial CUDA engine for LiquidAI LFM3-1.7B with Tree DFlash2 speculative decoding (greedy)."""
from .engine import Engine, find_loop, CLOSE_THINK
from .tokenizer import LFM3Tokenizer

__version__ = "0.1.0"
