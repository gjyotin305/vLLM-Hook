"""Tensors across vLLM's ``collective_rpc``: as ``(dtype name, shape, raw bytes)``.

The RPC goes through msgpack and converts arguments by annotation; a tensor there arrives as a plain list (seen on vLLM
0.32), so jlens sends bytes, which survive both directions unchanged.
"""
from __future__ import annotations

import torch


def pack(t: torch.Tensor) -> tuple:
    t = t.detach().contiguous().cpu()
    return (str(t.dtype).replace("torch.", ""), list(t.shape), t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")


def unpack(p) -> torch.Tensor:
    dtype, shape, raw = p
    dt = getattr(torch, dtype)
    if not raw:
        return torch.empty(list(shape), dtype=dt)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dt).reshape(list(shape))
