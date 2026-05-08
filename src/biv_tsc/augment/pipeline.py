"""Augmentation pipeline placeholder."""

from __future__ import annotations

import numpy as np


def apply_augment_pipeline(x: np.ndarray, pipeline: str = "none") -> np.ndarray:
    if pipeline in {"", "none", None}:
        return x
    raise NotImplementedError(f"augmentation pipeline is not implemented: {pipeline}")

