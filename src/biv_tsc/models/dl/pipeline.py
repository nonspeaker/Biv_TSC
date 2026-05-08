"""Cross-validation pipeline for PyTorch classifiers."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from biv_tsc.data.loader import ChannelMode, load_dataset
from biv_tsc.data.split import EvaluationPlan, make_evaluation_plan
from biv_tsc.evaluation.metrics import classification_summary
from biv_tsc.evaluation.results import dataset_output_dir, write_json
from biv_tsc.models.dl.common import (
    TrainConfig,
    apply_train_config_overrides,
    resolve_device,
    set_torch_threads,
)
from biv_tsc.models.dl.registry import build_dl_model
from biv_tsc.preprocess.pipeline import apply_preprocess
from biv_tsc.utils.console import print_dataset_info, print_split_info


def split_model_train_config(
    raw: dict[str, Any],
    seed: int,
    device: str | None,
) -> tuple[dict[str, Any], TrainConfig]:
    model_params = {key: value for key, value in raw.items() if key != "train"}
    train_raw = raw.get("train", {})
    if not isinstance(train_raw, dict):
        raise ValueError("DL model config key 'train' must be a mapping")
    base = TrainConfig(seed=seed, device=device)
    return model_params, apply_train_config_overrides(base, train_raw)


def predict_splits_dl(
    x: np.ndarray,
    y: np.ndarray,
    model: str,
    model_params: dict[str, Any],
    train_config: TrainConfig,
    plan: EvaluationPlan,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    y_true_parts = []
    pred_parts = []
    index_parts = []
    split_parts = []
    fit_seconds = 0.0
    predict_seconds = 0.0
    for offset, split in enumerate(plan.splits):
        fold_train = apply_train_config_overrides(train_config, {"seed": seed + offset})
        clf = build_dl_model(model, x[split.train_idx], y[split.train_idx], model_params, fold_train)
        result = train_torch_fold(
            clf,
            x[split.train_idx],
            y[split.train_idx],
            x[split.test_idx],
            y[split.test_idx],
            fold_train,
        )
        y_true_parts.append(y[split.test_idx])
        pred_parts.append(result.y_pred)
        index_parts.append(split.test_idx)
        split_parts.append(np.full(len(split.test_idx), split.label, dtype=object))
        fit_seconds += result.fit_seconds
        predict_seconds += result.predict_seconds
    return (
        np.concatenate(y_true_parts),
        np.concatenate(pred_parts),
        np.concatenate(index_parts),
        np.concatenate(split_parts),
        fit_seconds,
        predict_seconds,
    )


def train_torch_fold(clf, x_train, y_train, x_test, y_test, train_config: TrainConfig):
    from biv_tsc.models.dl import train_torch_classifier

    return train_torch_classifier(clf, x_train, y_train, x_test, y_test, cfg=train_config)


def run_dataset(
    path: Path,
    data_dir: Path,
    out_dir: Path | None,
    target: str,
    channel_mode: ChannelMode,
    model: str,
    model_config: dict[str, Any],
    evaluation: Any,
    seed: int,
    n_jobs: int,
    device: str | None,
    save_artifacts: bool = True,
    filter_pipeline: str = "none",
    normalize: str = "none",
    cv_shuffle: bool = True,
    flatten_single_dataset_artifacts: bool = False,
) -> dict[str, object]:
    x, y, metadata = load_dataset(path, target, channel_mode)
    x = apply_preprocess(x, filter_pipeline=filter_pipeline, normalize=normalize)
    label_counts = pd.Series(y).value_counts().sort_index()
    set_torch_threads(n_jobs)
    resolve_device(device, verbose=True)
    model_params, train_config = split_model_train_config(model_config, seed=seed, device=device)
    plan = make_evaluation_plan(y, path, evaluation, seed)
    print_dataset_info(x, y, metadata, target)
    print_split_info(y, plan)

    start = perf_counter()
    y_true, pred, eval_index, split_labels, fit_seconds, predict_seconds = predict_splits_dl(
        x=x,
        y=y,
        model=model,
        model_params=model_params,
        train_config=train_config,
        plan=plan,
        seed=seed,
    )
    seconds = perf_counter() - start

    dataset_out = (
        dataset_output_dir(
            out_dir,
            data_dir,
            path,
            flatten_single=flatten_single_dataset_artifacts,
        )
        if out_dir is not None
        else None
    )
    if save_artifacts and dataset_out is not None:
        dataset_out.mkdir(parents=True, exist_ok=True)
        report_text = classification_report(y_true, pred, digits=4, zero_division=0)
        (dataset_out / "classification_report.txt").write_text(
            report_text + "\n", encoding="utf-8"
        )
        pd.DataFrame(
            {
                "index": eval_index,
                "split": split_labels,
                "y_true": y_true,
                "y_pred": pred,
            }
        ).to_csv(dataset_out / "predictions.csv", index=False)

    scores = classification_summary(y_true, pred)
    summary = {
        **metadata,
        "target": target,
        "model": model,
        "model_params": model_params,
        "train_params": train_config.__dict__,
        "evaluation": plan.metadata,
        "filter_pipeline": filter_pipeline,
        "normalize": normalize,
        **scores,
        "train_seconds": round(fit_seconds, 3),
        "infer_seconds": round(predict_seconds, 3),
        "total_seconds": round(seconds, 3),
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "output_dir": str(dataset_out) if dataset_out is not None else "",
    }
    if save_artifacts and dataset_out is not None:
        write_json(summary, dataset_out / "summary.json")
    return summary


def run_many(
    paths: list[Path],
    data_dir: Path,
    out_dir: Path | None,
    target: str,
    channel_mode: ChannelMode,
    model: str,
    model_config: dict[str, Any],
    evaluation: Any,
    seed: int,
    n_jobs: int,
    device: str | None,
    save_artifacts: bool = True,
    filter_pipeline: str = "none",
    normalize: str = "none",
    cv_shuffle: bool = True,
) -> list[dict[str, object]]:
    if save_artifacts and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        print(f"[dl:{channel_mode}] {model} {path} running")
        try:
            row = run_dataset(
                path=path,
                data_dir=data_dir,
                out_dir=out_dir,
                target=target,
                channel_mode=channel_mode,
                model=model,
                model_config=model_config,
                evaluation=evaluation,
                seed=seed,
                n_jobs=n_jobs,
                device=device,
                save_artifacts=save_artifacts,
                filter_pipeline=filter_pipeline,
                normalize=normalize,
                cv_shuffle=cv_shuffle,
                flatten_single_dataset_artifacts=len(paths) == 1,
            )
        except Exception as exc:
            row = {
                "dataset": str(path),
                "channel_mode": channel_mode,
                "model": model,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"  failed: {row['error']}")
        else:
            print(
                f"  accuracy={row['accuracy']:.4f} "
                f"macro_f1={row['macro_f1']:.4f} "
                f"train_seconds={row['train_seconds']} "
                f"infer_seconds={row['infer_seconds']} "
                f"total_seconds={row['total_seconds']}"
            )
        rows.append(row)
    return rows
