"""Filter operators placeholder."""

from __future__ import annotations

import numpy as np


def apply_filter_pipeline(x: np.ndarray, pipeline: str = "none") -> np.ndarray:
    if pipeline in {"", "none", None}:
        return x
    raise NotImplementedError(f"filter pipeline is not implemented: {pipeline}")

