"""Small terminal formatting helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from biv_tsc.data.split import EvaluationPlan


def label_counts(y: np.ndarray) -> dict[str, int]:
    labels, counts = np.unique(y, return_counts=True)
    return {str(label): int(count) for label, count in zip(labels, counts)}


def compact_counts(counts: dict[str, int]) -> str:
    return "{" + ", ".join(f"{key}:{value}" for key, value in counts.items()) + "}"


def print_dataset_info(
    x: np.ndarray,
    y: np.ndarray,
    metadata: dict[str, Any],
    target: str,
) -> None:
    channels = ",".join(str(value) for value in metadata.get("channels", []))
    print(
        "  data: "
        f"X={tuple(x.shape)} target={target} channels=[{channels}] "
        f"classes={compact_counts(label_counts(y))}"
    )


def print_split_info(y: np.ndarray, plan: EvaluationPlan) -> None:
    print(f"  eval: {plan.resampling}/{plan.splitter} splits={len(plan.splits)}")
    if len(plan.splits) == 1:
        split = plan.splits[0]
        train_counts = compact_counts(label_counts(y[split.train_idx]))
        test_counts = compact_counts(label_counts(y[split.test_idx]))
        if split.val_idx is None:
            print(f"  split: train={len(split.train_idx)} {train_counts} test={len(split.test_idx)} {test_counts}")
        else:
            val_counts = compact_counts(label_counts(y[split.val_idx]))
            print(
                f"  split: train={len(split.train_idx)} {train_counts} "
                f"val={len(split.val_idx)} {val_counts} "
                f"test={len(split.test_idx)} {test_counts}"
            )
        return

    for split in plan.splits:
        train_counts = compact_counts(label_counts(y[split.train_idx]))
        test_counts = compact_counts(label_counts(y[split.test_idx]))
        if split.val_idx is None:
            print(
                f"  split {split.label}: "
                f"train={len(split.train_idx)} {train_counts} "
                f"test={len(split.test_idx)} {test_counts}"
            )
        else:
            val_counts = compact_counts(label_counts(y[split.val_idx]))
            print(
                f"  split {split.label}: "
                f"train={len(split.train_idx)} {train_counts} "
                f"val={len(split.val_idx)} {val_counts} "
                f"test={len(split.test_idx)} {test_counts}"
            )
