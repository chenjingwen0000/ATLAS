from __future__ import annotations

from typing import Optional

import torch


_DTYPE_ALIASES = {
    "auto": None,
    "float32": torch.float32, "fp32": torch.float32,
    "float16": torch.float16, "fp16": torch.float16,
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
}


def resolve_device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_dtype(dtype: str = "auto", device: Optional[torch.device] = None) -> torch.dtype:
    if dtype == "auto" or dtype is None:
        return torch.bfloat16 if device is not None and device.type == "cuda" else torch.float32
    if dtype not in _DTYPE_ALIASES:
        raise ValueError(f"Unknown dtype alias {dtype!r}. Options: {sorted(_DTYPE_ALIASES)}")
    return _DTYPE_ALIASES[dtype]
