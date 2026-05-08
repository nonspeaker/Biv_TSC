"""Normalization operators."""

from __future__ import annotations

import numpy as np


def znorm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / np.maximum(std, eps)


def apply_normalize(x: np.ndarray, mode: str = "none") -> np.ndarray:
    if mode in {"", "none", None}:
        return x
    if mode in {"znorm", "case_znorm"}:
        return znorm(x)
    raise NotImplementedError(f"normalization is not implemented: {mode}")

