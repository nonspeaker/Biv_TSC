"""Common preprocessing helpers."""

from __future__ import annotations

import numpy as np


def ensure_float32(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32, copy=False)

