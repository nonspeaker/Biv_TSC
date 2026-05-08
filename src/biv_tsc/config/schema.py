"""Typed configuration objects used by CLI entry points."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int = 42
    n_jobs: int = -1


@dataclass(frozen=True)
class DataConfig:
    path: str = "data/all_operating/100ppc/noise_20pct.npz"
    data_dir: Path = Path("data")
    pattern: str = "**/*.npz"
    target: str = "class4_label_id"
    channel_mode: str = "bivariate"


@dataclass(frozen=True)
class EvaluationSplitterConfig:
    type: str = "stratified"
    train_ratio: float = 0.7
    val_ratio: float | None = None
    n_splits: int = 5
    shuffle: bool = True
    group_key: str | None = None


@dataclass(frozen=True)
class EvaluationConfig:
    resampling: str = "holdout"
    splitter: EvaluationSplitterConfig = field(default_factory=EvaluationSplitterConfig)


@dataclass(frozen=True)
class PreprocessConfig:
    filter_pipeline: str = "none"
    normalize: str = "znorm"


@dataclass(frozen=True)
class AugmentConfig:
    pipeline: str = "none"
    copies: int = 1
    jitter_sigma: float = 0.01
    scaling_sigma: float = 0.1


@dataclass(frozen=True)
class IOConfig:
    output_root: Path = Path("experiments/runs")
    save_csv: str = ""


@dataclass(frozen=True)
class RunConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    io: IOConfig = field(default_factory=IOConfig)


def run_config_from_dict(raw: dict[str, Any]) -> RunConfig:
    runtime = raw.get("runtime", {})
    data = raw.get("data", {})
    evaluation = raw.get("evaluation", {})
    splitter = evaluation.get("splitter", {}) if isinstance(evaluation, dict) else {}
    preprocess = raw.get("preprocess", {})
    augment = raw.get("augment", {})
    io = raw.get("io", {})
    return RunConfig(
        runtime=RuntimeConfig(
            seed=int(runtime.get("seed", 42)),
            n_jobs=int(runtime.get("n_jobs", -1)),
        ),
        data=DataConfig(
            path=str(data.get("path", "data/all_operating/100ppc/noise_20pct.npz")),
            data_dir=Path(data.get("data_dir", "data")),
            pattern=str(data.get("pattern", "**/*.npz")),
            target=str(data.get("target", "class4_label_id")),
            channel_mode=str(data.get("channel_mode", "bivariate")),
        ),
        evaluation=EvaluationConfig(
            resampling=str(evaluation.get("resampling", "holdout")),
            splitter=EvaluationSplitterConfig(
                type=str(splitter.get("type", "stratified")),
                train_ratio=float(splitter.get("train_ratio", 0.7)),
                val_ratio=(
                    None
                    if splitter.get("val_ratio") is None
                    else float(splitter.get("val_ratio"))
                ),
                n_splits=int(splitter.get("n_splits", 5)),
                shuffle=bool(splitter.get("shuffle", True)),
                group_key=splitter.get("group_key"),
            ),
        ),
        preprocess=PreprocessConfig(
            filter_pipeline=str(preprocess.get("filter_pipeline", "none")),
            normalize=str(preprocess.get("normalize", "znorm")),
        ),
        augment=AugmentConfig(
            pipeline=str(augment.get("pipeline", "none")),
            copies=int(augment.get("copies", 1)),
            jitter_sigma=float(augment.get("jitter_sigma", 0.01)),
            scaling_sigma=float(augment.get("scaling_sigma", 0.1)),
        ),
        io=IOConfig(
            output_root=Path(io.get("output_root", "experiments/runs")),
            save_csv=str(io.get("save_csv", "")),
        ),
    )
