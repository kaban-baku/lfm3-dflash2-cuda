"""Builds the CUDA extensions once (torch.utils.cpp_extension.load_inline) for the GPU in use."""
import os

import torch
from torch.utils.cpp_extension import load_inline

BUILD_ROOT = os.environ.get("LFM3TREE_BUILD", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build"))


def arch_flag():
    major, minor = torch.cuda.get_device_capability()
    if major < 8:
        raise RuntimeError(f"needs an NVIDIA GPU with compute capability 8.0 or newer (Ampere, RTX 30 series and later); found {major}.{minor}")
    return f"-arch=sm_{major}{minor}"


def build(name, cpp, cu, functions, extra=()):
    arch = arch_flag()
    d = os.path.join(BUILD_ROOT, f"{name}_{arch[6:]}")
    os.makedirs(d, exist_ok=True)
    return load_inline(f"{name}_{arch[6:]}", cpp, cuda_sources=cu, functions=functions, verbose=False,
                       extra_cuda_cflags=["-O3", arch, *extra], build_directory=d)
