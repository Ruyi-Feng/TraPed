"""Select a stable scaled-dot-product attention backend."""
from __future__ import annotations

import torch


ATTENTION_BACKENDS = ("auto", "math")


def configure_attention_backend(name: str) -> None:
    if name not in ATTENTION_BACKENDS:
        raise ValueError(f"unknown attention backend {name!r}")
    if name != "math" or not torch.cuda.is_available():
        return
    # The math kernel is slower but avoids Windows driver crashes observed for
    # large masked BF16 attention workloads in the fused CUDA SDP path.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
