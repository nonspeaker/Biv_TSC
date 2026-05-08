"""Reusable supervised aeon training/evaluation pipeline."""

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
from biv_tsc.models.registry import build_classifier
from biv_tsc.models.aeon.registry import uses_tensorflow
from biv_tsc.preprocess.pipeline import apply_preprocess
from biv_tsc.utils.console import print_dataset_info, print_split_info
from biv_tsc.utils.tensorflow_runtime import print_tensorflow_device


def run_dataset(
    path: Path,
    data_dir: Path,
    out_dir: Path | None,
    target: str,
    channel_mode: ChannelMode,
    model: str,
    model_params: dict[str, Any],
    evaluation: Any,
    seed: int,
    n_jobs: int,
    save_artifacts: bool = True,
    filter_pipeline: str = "none",
    normalize: str = "none",
    cv_shuffle: bool = True,
    flatten_single_dataset_artifacts: bool = False,
) -> dict[str, object]:
    x, y, metadata = load_dataset(path, target, channel_mode)
    x = apply_preprocess(x, filter_pipeline=filter_pipeline, normalize=normalize)
    label_counts = pd.Series(y).value_counts().sort_index()
    plan = make_evaluation_plan(y, path, evaluation, seed)
    print_dataset_info(x, y, metadata, target)
    print_split_info(y, plan)

    start = perf_counter()
    y_true, pred, eval_index, split_labels, fit_seconds, predict_seconds = predict_splits(
        x=x,
        y=y,
        plan=plan,
        model=model,
        model_params=model_params,
        seed=seed,
        n_jobs=n_jobs,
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


def predict_splits(
    x,
    y,
    plan: EvaluationPlan,
    model: str,
    model_params: dict[str, Any],
    seed: int,
    n_jobs: int,
):
    y_true_parts = []
    pred_parts = []
    index_parts = []
    split_parts = []
    fit_seconds = 0.0
    predict_seconds = 0.0
    for offset, split in enumerate(plan.splits):
        clf = build_classifier(model, model_params, seed=seed + offset, n_jobs=n_jobs)
        fit_start = perf_counter()
        clf.fit(x[split.train_idx], y[split.train_idx])
        fit_seconds += perf_counter() - fit_start
        predict_start = perf_counter()
        fold_pred = clf.predict(x[split.test_idx])
        predict_seconds += perf_counter() - predict_start
        y_true_parts.append(y[split.test_idx])
        pred_parts.append(fold_pred)
        index_parts.append(split.test_idx)
        split_parts.append(np.full(len(split.test_idx), split.label, dtype=object))
    return (
        np.concatenate(y_true_parts),
        np.concatenate(pred_parts),
        np.concatenate(index_parts),
        np.concatenate(split_parts),
        fit_seconds,
        predict_seconds,
    )


def run_many(
    paths: list[Path],
    data_dir: Path,
    out_dir: Path | None,
    target: str,
    channel_mode: ChannelMode,
    model: str,
    model_params: dict[str, Any],
    evaluation: Any,
    seed: int,
    n_jobs: int,
    save_artifacts: bool = True,
    filter_pipeline: str = "none",
    normalize: str = "none",
    cv_shuffle: bool = True,
) -> list[dict[str, object]]:
    if save_artifacts and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    if uses_tensorflow(model):
        print_tensorflow_device()
    rows = []
    for path in paths:
        print(f"[aeon:{channel_mode}] {model} {path} running")
        try:
            row = run_dataset(
                path=path,
                data_dir=data_dir,
                out_dir=out_dir,
                target=target,
                channel_mode=channel_mode,
                model=model,
                model_params=model_params,
                evaluation=evaluation,
                seed=seed,
                n_jobs=n_jobs,
                save_artifacts=save_artifacts,
                filter_pipeline=filter_pipeline,
                normalize=normalize,
                cv_shuffle=cv_shuffle,
                flatten_single_dataset_artifacts=len(paths) == 1,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if uses_tensorflow(model) and "DNN library initialization failed" in str(exc):
                error += (
                    " Hint: TensorFlow found a GPU but failed to initialize the DNN "
                    "library. Check CUDA/cuDNN compatibility, or run with "
                    "CUDA_VISIBLE_DEVICES=-1 to force CPU."
                )
            row = {
                "dataset": str(path),
                "channel_mode": channel_mode,
                "error": error,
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
