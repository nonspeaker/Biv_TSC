#!/usr/bin/env python3
"""Analyze TFContrast time-series data with aeon time-series tools."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_DATA = Path("data/nominal/100ppc/noise_00pct.npz")
DEFAULT_CACHE_ROOT = Path("outputs/cache")
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(DEFAULT_CACHE_ROOT / "numba"))

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from aeon.classification.convolution_based import RocketClassifier
    from aeon.clustering import TimeSeriesKMeans
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import LabelEncoder
except ImportError as exc:  # pragma: no cover - user environment check
    raise SystemExit(
        "Missing aeon or another dependency. Install with:\n"
        "  pip install aeon numpy pandas scikit-learn matplotlib\n"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a TFContrast .npz time-series dataset with aeon."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Input .npz file")
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Sample metadata CSV; defaults to the .csv with the same stem as --data",
    )
    parser.add_argument(
        "--label",
        default="class4_label",
        help="CSV label column for grouping/classification, e.g. class4_label",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/aeon_tsc"))
    parser.add_argument("--n-kernels", type=int, default=1000, help="ROCKET kernels")
    parser.add_argument("--folds", type=int, default=5, help="Cross-validation folds")
    parser.add_argument("--clusters", type=int, default=4, help="TimeSeriesKMeans clusters")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_npz(path: Path) -> tuple[np.ndarray, list[str], dict[str, object]]:
    data = np.load(path, allow_pickle=True)
    if "X" not in data.files:
        raise KeyError(f"{path} does not contain X. Available arrays: {data.files}")

    x_raw = np.asarray(data["X"])
    if x_raw.ndim != 3:
        raise ValueError(f"Expected X to be 3D, got shape {x_raw.shape}")

    channels = (
        [str(item) for item in np.asarray(data["channels"]).tolist()]
        if "channels" in data.files
        else []
    )
    meta = {}
    for key in data.files:
        if key in {"X", "channels"}:
            continue
        value = np.asarray(data[key])
        meta[key] = value.item() if value.shape == () else value.tolist()

    return x_raw, channels, meta


def to_aeon_layout(x_raw: np.ndarray, n_channels_hint: int | None) -> np.ndarray:
    """Return X as (n_cases, n_channels, n_timepoints)."""
    if n_channels_hint and x_raw.shape[1] == n_channels_hint:
        return x_raw
    if n_channels_hint and x_raw.shape[2] == n_channels_hint:
        return np.transpose(x_raw, (0, 2, 1))
    if x_raw.shape[1] <= x_raw.shape[2]:
        return x_raw
    return np.transpose(x_raw, (0, 2, 1))


def load_metadata(npz_path: Path, meta_path: Path | None, expected_rows: int) -> pd.DataFrame:
    csv_path = meta_path if meta_path else npz_path.with_suffix(".csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    meta = pd.read_csv(csv_path)
    if len(meta) != expected_rows:
        raise ValueError(
            f"CSV rows ({len(meta)}) do not match X cases ({expected_rows}): {csv_path}"
        )
    return meta


def write_summary(
    out_dir: Path,
    data_path: Path,
    x_raw: np.ndarray,
    x_aeon: np.ndarray,
    channels: list[str],
    npz_meta: dict[str, object],
    frame: pd.DataFrame,
    label_col: str,
) -> None:
    channel_names = channels or [f"channel_{idx}" for idx in range(x_aeon.shape[1])]
    rows = []
    for idx, name in enumerate(channel_names):
        values = x_aeon[:, idx, :]
        rows.append(
            {
                "channel": name,
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "p25": float(np.quantile(values, 0.25)),
                "median": float(np.quantile(values, 0.50)),
                "p75": float(np.quantile(values, 0.75)),
                "max": float(values.max()),
            }
        )

    pd.DataFrame(rows).to_csv(out_dir / "channel_summary.csv", index=False)

    label_counts = frame[label_col].value_counts().rename_axis(label_col).reset_index(name="count")
    label_counts.to_csv(out_dir / "label_counts.csv", index=False)

    summary = {
        "data": str(data_path),
        "raw_shape": list(x_raw.shape),
        "aeon_shape": list(x_aeon.shape),
        "channels": channel_names,
        "npz_metadata": npz_meta,
        "label_column": label_col,
        "label_counts": dict(zip(label_counts[label_col], label_counts["count"])),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        # Channel names and labels may contain non-ASCII values in other datasets.
        encoding="utf-8",
    )


def plot_overview(out_dir: Path, x_aeon: np.ndarray, frame: pd.DataFrame, label_col: str) -> None:
    channel_names = [f"ch{idx}" for idx in range(x_aeon.shape[1])]

    fig, axes = plt.subplots(len(channel_names), 1, figsize=(10, 3 * len(channel_names)), sharex=True)
    if len(channel_names) == 1:
        axes = [axes]

    labels = frame[label_col].astype(str).to_numpy()
    for channel_idx, ax in enumerate(axes):
        for label in sorted(np.unique(labels)):
            subset = x_aeon[labels == label, channel_idx, :]
            mean = subset.mean(axis=0)
            std = subset.std(axis=0)
            ax.plot(mean, label=str(label), linewidth=1.5)
            ax.fill_between(np.arange(mean.size), mean - std, mean + std, alpha=0.15)
        ax.set_title(f"{channel_names[channel_idx]} mean +/- std by {label_col}")
        ax.set_ylabel("value")
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("timepoint")
    axes[0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "class_mean_std.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    frame[label_col].value_counts().plot.bar(ax=ax)
    ax.set_title(f"{label_col} distribution")
    ax.set_xlabel(label_col)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_dir / "label_distribution.png", dpi=160)
    plt.close(fig)


def run_classification(
    out_dir: Path,
    x_aeon: np.ndarray,
    y_text: np.ndarray,
    folds: int,
    n_kernels: int,
    seed: int,
) -> None:
    min_class_size = int(pd.Series(y_text).value_counts().min())
    n_splits = min(folds, min_class_size)
    if n_splits < 2:
        (out_dir / "classification_report.txt").write_text(
            "Skipped classification: each class needs at least 2 samples.\n",
            encoding="utf-8",
        )
        return

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_text)
    clf = RocketClassifier(n_kernels=n_kernels, random_state=seed)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(clf, x_aeon, y, cv=cv, n_jobs=-1)

    report = classification_report(y, pred, target_names=encoder.classes_, digits=4)
    (out_dir / "classification_report.txt").write_text(report + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y,
        pred,
        display_labels=encoder.classes_,
        xticks_rotation=45,
        ax=ax,
        colorbar=False,
    )
    ax.set_title("ROCKET cross-validation confusion matrix")
    fig.tight_layout()
    fig.savefig(out_dir / "rocket_confusion_matrix.png", dpi=160)
    plt.close(fig)


def run_clustering(out_dir: Path, x_aeon: np.ndarray, n_clusters: int, seed: int) -> None:
    n_clusters = min(n_clusters, x_aeon.shape[0])
    clusterer = TimeSeriesKMeans(
        n_clusters=n_clusters,
        distance="euclidean",
        averaging_method="mean",
        n_init=5,
        max_iter=50,
        random_state=seed,
    )
    clusters = clusterer.fit_predict(x_aeon)
    pd.DataFrame({"sample_index": np.arange(len(clusters)), "cluster": clusters}).to_csv(
        out_dir / "kmeans_clusters.csv", index=False
    )


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    x_raw, channels, npz_meta = load_npz(args.data)
    x_aeon = to_aeon_layout(x_raw, len(channels) if channels else None)
    frame = load_metadata(args.data, args.meta, x_aeon.shape[0])

    if args.label not in frame.columns:
        raise KeyError(f"Missing label column {args.label!r}. Columns: {list(frame.columns)}")

    y_text = frame[args.label].astype(str).to_numpy()
    write_summary(args.out, args.data, x_raw, x_aeon, channels, npz_meta, frame, args.label)
    plot_overview(args.out, x_aeon, frame, args.label)
    run_classification(args.out, x_aeon, y_text, args.folds, args.n_kernels, args.seed)
    run_clustering(args.out, x_aeon, args.clusters, args.seed)

    print(f"raw X shape:   {x_raw.shape}")
    print(f"aeon X shape:  {x_aeon.shape}")
    print(f"label column:  {args.label}")
    print(f"outputs:       {args.out}")


if __name__ == "__main__":
    main()
