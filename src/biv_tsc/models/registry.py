"""Unified model registry used by CLI scripts."""

from __future__ import annotations

from biv_tsc.models.aeon.registry import ALGORITHMS, AlgorithmSpec, build_classifier
from biv_tsc.models.dl.registry import DL_MODELS, DLModelSpec, build_dl_model, dl_model_names

VALID_BACKENDS = {"aeon", "torch"}


def list_models(backend: str | None = None) -> list[str]:
    if backend == "aeon":
        return sorted(ALGORITHMS)
    if backend == "torch":
        return dl_model_names()
    if backend is not None:
        raise ValueError(f"unknown backend: {backend}")
    return sorted([*ALGORITHMS, *DL_MODELS])


__all__ = [
    "ALGORITHMS",
    "DL_MODELS",
    "VALID_BACKENDS",
    "AlgorithmSpec",
    "DLModelSpec",
    "build_classifier",
    "build_dl_model",
    "list_models",
]
