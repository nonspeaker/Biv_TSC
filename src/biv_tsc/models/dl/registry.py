"""Registry for PyTorch time-series classifiers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


Builder = Callable[[np.ndarray, np.ndarray, dict[str, Any], Any], object]


@dataclass(frozen=True)
class DLModelSpec:
    name: str
    description: str
    builder: Builder
    backend: str = "torch"
    supported_inputs: frozenset[str] = frozenset({"bivariate", "vo", "il"})


def _num_classes(y: np.ndarray) -> int:
    return int(len(set(np.asarray(y).tolist())))


def _fcn(x: np.ndarray, y: np.ndarray, params: dict[str, Any], train: Any) -> object:
    from biv_tsc.models.dl import FCNClassifier

    return FCNClassifier(
        input_channels=x.shape[1],
        num_classes=_num_classes(y),
        base_filters=int(params.get("base_filters", train.base_filters)),
        dropout=float(params.get("dropout", train.dropout)),
    )


def _esn(x: np.ndarray, y: np.ndarray, params: dict[str, Any], train: Any) -> object:
    from biv_tsc.models.dl import ESNClassifier

    return ESNClassifier(
        input_channels=x.shape[1],
        num_classes=_num_classes(y),
        reservoir_size=int(params.get("reservoir_size", 256)),
        spectral_radius=float(params.get("spectral_radius", 0.9)),
        input_scale=float(params.get("input_scale", 0.5)),
        leak_rate=float(params.get("leak_rate", 0.3)),
        sparsity=float(params.get("sparsity", 0.9)),
        reservoir_bias=float(params.get("reservoir_bias", 0.0)),
        dropout=float(params.get("dropout", train.dropout)),
        seed=int(params.get("seed", train.seed)),
    )


def _inception(x: np.ndarray, y: np.ndarray, params: dict[str, Any], train: Any) -> object:
    from biv_tsc.models.dl import InceptionTimeClassifier

    kernel_sizes = tuple(int(value) for value in params.get("kernel_sizes", [9, 19, 39]))
    return InceptionTimeClassifier(
        input_channels=x.shape[1],
        num_classes=_num_classes(y),
        num_blocks=int(params.get("num_blocks", 3)),
        out_channels=int(params.get("out_channels", 32)),
        bottleneck_channels=int(params.get("bottleneck_channels", 32)),
        kernel_sizes=kernel_sizes,
        dropout=float(params.get("dropout", train.dropout)),
        residual=bool(params.get("residual", True)),
    )


def _patch_cnn(x: np.ndarray, y: np.ndarray, params: dict[str, Any], train: Any) -> object:
    from biv_tsc.models.dl import PatchCNNClassifier

    return PatchCNNClassifier(
        input_channels=x.shape[1],
        num_classes=_num_classes(y),
        patch_size=int(params.get("patch_size", 11)),
        patch_stride=int(params.get("patch_stride", 4)),
        d_model=int(params.get("d_model", 96)),
        num_blocks=int(params.get("num_blocks", 3)),
        head_hidden=int(params.get("head_hidden", 128)),
        dropout=float(params.get("dropout", train.dropout)),
    )


def _patch_transformer(
    x: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    train: Any,
) -> object:
    from biv_tsc.models.dl import PatchTransformerClassifier

    return PatchTransformerClassifier(
        input_channels=x.shape[1],
        input_length=x.shape[-1],
        num_classes=_num_classes(y),
        patch_size=int(params.get("patch_size", 12)),
        patch_stride=int(params.get("patch_stride", 6)),
        d_model=int(params.get("d_model", 64)),
        n_heads=int(params.get("n_heads", 4)),
        n_layers=int(params.get("n_layers", 2)),
        dim_feedforward=int(params.get("dim_feedforward", 128)),
        dropout=float(params.get("dropout", train.dropout)),
    )


def _shapelet_deep(x: np.ndarray, y: np.ndarray, params: dict[str, Any], train: Any) -> object:
    from biv_tsc.models.dl import ShapeletDeepClassifier

    return ShapeletDeepClassifier(
        input_channels=x.shape[1],
        num_classes=_num_classes(y),
        shapelet_length=int(params.get("shapelet_length", 11)),
        num_shapelets=int(params.get("num_shapelets", 32)),
        dropout=float(params.get("dropout", train.dropout)),
    )


DL_MODELS: dict[str, DLModelSpec] = {
    "esn": DLModelSpec("ESN", "Echo State Network classifier", _esn),
    "fcn": DLModelSpec("FCN", "Fully Convolutional Network classifier", _fcn),
    "inception": DLModelSpec("InceptionTime", "InceptionTime classifier", _inception),
    "patch_cnn": DLModelSpec("PatchCNN", "Patch-based CNN classifier", _patch_cnn),
    "patch_transformer": DLModelSpec(
        "PatchTransformer",
        "Patch-based Transformer classifier",
        _patch_transformer,
    ),
    "shapelet_deep": DLModelSpec(
        "ShapeletDeep",
        "Learnable shapelet convolution classifier",
        _shapelet_deep,
    ),
}


def dl_model_names() -> list[str]:
    return sorted(DL_MODELS)


def build_dl_model(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    train_config: Any,
) -> object:
    try:
        spec = DL_MODELS[name]
    except KeyError as exc:
        known = ", ".join(dl_model_names())
        raise KeyError(f"unknown DL model {name!r}; available: {known}") from exc
    return spec.builder(x, y, params, train_config)
