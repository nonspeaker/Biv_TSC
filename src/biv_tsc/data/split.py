"""Split utilities for reusable supervised pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    StratifiedKFold,
    train_test_split,
)


@dataclass(frozen=True)
class Split:
    label: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    val_idx: np.ndarray | None = None


@dataclass(frozen=True)
class EvaluationPlan:
    resampling: str
    splitter: str
    splits: list[Split]
    metadata: dict[str, object]


def make_evaluation_plan(
    y: np.ndarray,
    dataset_path: Path,
    evaluation: Any,
    seed: int,
) -> EvaluationPlan:
    resampling = evaluation.resampling
    splitter = evaluation.splitter
    groups = load_groups(dataset_path, splitter.group_key) if splitter.group_key else None

    if resampling == "holdout":
        splits = [
            make_holdout_split(
                y=y,
                splitter_type=splitter.type,
                train_ratio=splitter.train_ratio,
                val_ratio=splitter.val_ratio,
                seed=seed,
                shuffle=splitter.shuffle,
                groups=groups,
            )
        ]
    elif resampling == "kfold":
        splits = make_kfold_splits(
            y=y,
            splitter_type=splitter.type,
            n_splits=splitter.n_splits,
            val_ratio=splitter.val_ratio,
            seed=seed,
            shuffle=splitter.shuffle,
            groups=groups,
        )
    elif resampling == "leave_one_group_out":
        if groups is None:
            raise ValueError("leave_one_group_out requires evaluation.splitter.group_key")
        logo = LeaveOneGroupOut()
        splits = []
        for idx, (train_idx, test_idx) in enumerate(logo.split(np.zeros_like(y), y, groups)):
            test_groups = sorted(str(value) for value in np.unique(groups[test_idx]))
            label = f"group_{test_groups[0]}" if len(test_groups) == 1 else f"split_{idx}"
            train_idx, val_idx = split_validation_from_train(
                train_idx=np.asarray(train_idx),
                y=y,
                val_ratio=splitter.val_ratio,
                seed=seed + idx,
                shuffle=splitter.shuffle,
                stratified=False,
                groups=groups,
            )
            splits.append(
                Split(label, np.asarray(train_idx), np.asarray(test_idx), val_idx)
            )
    else:
        raise ValueError(f"unsupported evaluation.resampling: {resampling}")

    return EvaluationPlan(
        resampling=resampling,
        splitter=splitter.type,
        splits=splits,
        metadata={
            "resampling": resampling,
            "splitter": splitter.type,
            "n_splits": len(splits),
            "train_ratio": splitter.train_ratio,
            "val_ratio": splitter.val_ratio,
            "test_ratio": (
                infer_test_ratio(splitter.train_ratio, splitter.val_ratio)
                if resampling == "holdout"
                else None
            ),
            "val_scope": "dataset" if resampling == "holdout" else "train_split",
            "group_key": splitter.group_key or "",
            "shuffle": splitter.shuffle,
        },
    )


def make_holdout_split(
    y: np.ndarray,
    splitter_type: str,
    train_ratio: float,
    val_ratio: float | None,
    seed: int,
    shuffle: bool,
    groups: np.ndarray | None,
) -> Split:
    validate_holdout_ratios(train_ratio, val_ratio)
    idx = np.arange(len(y))
    if splitter_type == "random":
        train_idx, val_idx, test_idx = split_indices_by_ratio(
            idx=idx,
            y=y,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            shuffle=shuffle,
            stratified=False,
        )
    elif splitter_type == "stratified":
        train_idx, val_idx, test_idx = split_indices_by_ratio(
            idx=idx,
            y=y,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            shuffle=shuffle,
            stratified=True,
        )
    elif splitter_type == "within_group_stratified":
        if groups is None:
            raise ValueError("within_group_stratified requires evaluation.splitter.group_key")
        train_parts = []
        val_parts = []
        test_parts = []
        for offset, group in enumerate(np.unique(groups)):
            group_idx = idx[groups == group]
            group_y = y[group_idx]
            train_part, val_part, test_part = split_indices_by_ratio(
                idx=group_idx,
                y=group_y,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=seed + offset,
                shuffle=shuffle,
                stratified=can_stratify(group_y),
            )
            train_parts.append(train_part)
            if val_part is not None:
                val_parts.append(val_part)
            test_parts.append(test_part)
        train_idx = np.concatenate(train_parts)
        val_idx = np.concatenate(val_parts) if val_parts else None
        test_idx = np.concatenate(test_parts)
    else:
        raise ValueError(f"unsupported holdout splitter: {splitter_type}")
    return Split(
        "holdout",
        np.asarray(train_idx),
        np.asarray(test_idx),
        None if val_idx is None else np.asarray(val_idx),
    )


def validate_holdout_ratios(train_ratio: float, val_ratio: float | None) -> None:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")
    if val_ratio is None:
        return
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1")


def infer_test_ratio(train_ratio: float, val_ratio: float | None) -> float:
    return round(1.0 - train_ratio - (val_ratio or 0.0), 10)


def split_indices_by_ratio(
    idx: np.ndarray,
    y: np.ndarray,
    train_ratio: float,
    val_ratio: float | None,
    seed: int,
    shuffle: bool,
    stratified: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    stratify = y if stratified and can_stratify(y) else None
    if not val_ratio:
        train_idx, test_idx = train_test_split(
            idx,
            train_size=train_ratio,
            random_state=seed,
            shuffle=shuffle,
            stratify=stratify,
        )
        return np.asarray(train_idx), None, np.asarray(test_idx)

    train_idx, temp_idx, _, temp_y = train_test_split(
        idx,
        y,
        train_size=train_ratio,
        random_state=seed,
        shuffle=shuffle,
        stratify=stratify,
    )
    temp_ratio = 1.0 - train_ratio
    val_fraction_of_temp = val_ratio / temp_ratio
    temp_stratify = temp_y if stratified and can_stratify(temp_y) else None
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_fraction_of_temp,
        random_state=seed + 1,
        shuffle=shuffle,
        stratify=temp_stratify,
    )
    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)


def make_kfold_splits(
    y: np.ndarray,
    splitter_type: str,
    n_splits: int,
    val_ratio: float | None,
    seed: int,
    shuffle: bool,
    groups: np.ndarray | None,
) -> list[Split]:
    x_placeholder = np.zeros_like(y)
    if splitter_type == "random":
        cv = KFold(n_splits=int(n_splits), shuffle=shuffle, random_state=seed if shuffle else None)
        iterator = cv.split(x_placeholder)
    elif splitter_type == "stratified":
        cv = make_stratified_cv(y, n_splits=n_splits, shuffle=shuffle, seed=seed)
        iterator = cv.split(x_placeholder, y)
    elif splitter_type == "group":
        if groups is None:
            raise ValueError("group kfold requires evaluation.splitter.group_key")
        usable = min(int(n_splits), len(np.unique(groups)))
        if usable < 2:
            raise ValueError("group kfold requires at least 2 groups")
        cv = GroupKFold(n_splits=usable)
        iterator = cv.split(x_placeholder, y, groups)
    else:
        raise ValueError(f"unsupported kfold splitter: {splitter_type}")
    splits = []
    for idx, (train_idx, test_idx) in enumerate(iterator):
        train_idx, val_idx = split_validation_from_train(
            train_idx=np.asarray(train_idx),
            y=y,
            val_ratio=val_ratio,
            seed=seed + idx,
            shuffle=shuffle,
            stratified=splitter_type == "stratified",
            groups=groups if splitter_type == "group" else None,
        )
        splits.append(Split(f"fold_{idx}", train_idx, np.asarray(test_idx), val_idx))
    return splits


def split_validation_from_train(
    train_idx: np.ndarray,
    y: np.ndarray,
    val_ratio: float | None,
    seed: int,
    shuffle: bool,
    stratified: bool,
    groups: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if not val_ratio:
        return np.asarray(train_idx), None
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}")
    if groups is not None:
        train_groups = np.unique(groups[train_idx])
        if len(train_groups) < 2:
            raise ValueError("group validation split requires at least 2 training groups")
        group_train, group_val = train_test_split(
            train_groups,
            train_size=1.0 - val_ratio,
            random_state=seed,
            shuffle=shuffle,
        )
        final_train_idx = train_idx[np.isin(groups[train_idx], group_train)]
        val_idx = train_idx[np.isin(groups[train_idx], group_val)]
        return np.asarray(final_train_idx), np.asarray(val_idx)

    train_y = y[train_idx]
    stratify = train_y if stratified and can_stratify(train_y) else None
    final_train_idx, val_idx = train_test_split(
        train_idx,
        train_size=1.0 - val_ratio,
        random_state=seed,
        shuffle=shuffle,
        stratify=stratify,
    )
    return np.asarray(final_train_idx), np.asarray(val_idx)


def make_stratified_cv(
    y: np.ndarray,
    n_splits: int,
    shuffle: bool,
    seed: int,
) -> StratifiedKFold:
    _, counts = np.unique(y, return_counts=True)
    usable_splits = min(int(n_splits), int(counts.min()))
    if usable_splits < 2:
        raise ValueError("each class needs at least 2 samples for cross-validation")
    return StratifiedKFold(n_splits=usable_splits, shuffle=shuffle, random_state=seed)


def can_stratify(y: np.ndarray) -> bool:
    _, counts = np.unique(y, return_counts=True)
    return len(counts) > 1 and int(counts.min()) >= 2


def load_groups(path: Path, group_key: str | None) -> np.ndarray:
    if not group_key:
        raise ValueError("group_key is required")
    with np.load(path, allow_pickle=True) as npz:
        if group_key not in npz.files:
            raise KeyError(f"{path} missing group_key array: {group_key}")
        return np.asarray(npz[group_key])


def stratified_ratio_split(
    y: np.ndarray,
    train_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    split = make_holdout_split(y, "stratified", train_ratio, None, seed, True, None)
    return split.train_idx, split.test_idx


__all__ = [
    "EvaluationPlan",
    "GroupKFold",
    "KFold",
    "LeaveOneGroupOut",
    "Split",
    "StratifiedKFold",
    "make_evaluation_plan",
    "make_stratified_cv",
    "stratified_ratio_split",
]
