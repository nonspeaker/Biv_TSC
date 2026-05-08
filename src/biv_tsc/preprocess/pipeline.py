"""Two-stage preprocessing pipeline: filter first, normalize second."""

from __future__ import annotations

import numpy as np

from biv_tsc.preprocess.filters import apply_filter_pipeline
from biv_tsc.preprocess.normalize import apply_normalize


def apply_preprocess(
    x: np.ndarray,
    filter_pipeline: str = "none",
    normalize: str = "none",
) -> np.ndarray:
    x = apply_filter_pipeline(x, filter_pipeline)
    return apply_normalize(x, normalize)

