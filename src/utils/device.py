"""Device selection with MPS / CUDA / CPU fallback."""
from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def select_device(preference: str = "auto") -> torch.device:
    pref = preference.lower()
    if pref == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("MPS requested but unavailable; falling back to CPU")
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("CUDA requested but unavailable; falling back to CPU")
        return torch.device("cpu")
    return torch.device("cpu")


def memory_summary(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.memory_summary(device=device, abbreviated=True)
    return f"device={device.type} (no detailed memory API)"
