"""Result path and CSV helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json

import pandas as pd

from biv_tsc.utils.path import path_slug, relative_or_name


def write_results_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def write_results_json(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dataset_output_dir(
    out_dir: Path,
    data_dir: Path,
    dataset_path: Path,
    flatten_single: bool = False,
) -> Path:
    if flatten_single:
        return out_dir
    return out_dir / relative_or_name(dataset_path, data_dir).with_suffix("")


def data_collection_slug(paths: list[Path], data_dir: Path) -> str:
    if len(paths) == 1:
        return path_slug(relative_or_name(paths[0].with_suffix(""), data_dir))
    parent_parts = {
        relative_or_name(path.parent, data_dir).as_posix()
        for path in paths
    }
    if len(parent_parts) == 1:
        parent = path_slug(Path(next(iter(parent_parts))))
        return f"{parent}__{len(paths)}datasets"
    return f"{len(paths)}datasets"


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def derive_run_dir(
    paths: list[Path],
    data_dir: Path,
    channel: str,
    model: str,
    target: str,
    root: Path,
) -> Path:
    data_slug = data_collection_slug(paths, data_dir)
    return (
        root
        / target
        / channel
        / model
        / data_slug
        / timestamp_slug()
    )
