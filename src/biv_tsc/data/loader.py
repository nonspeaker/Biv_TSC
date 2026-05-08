"""Data loading interface."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

ChannelMode = Literal["bivariate", "vo", "il"]


def resolve_data_paths(data_dir: Path, data: str) -> list[Path]:
    candidate = Path(data)
    if candidate.is_absolute() and candidate.exists():
        return [candidate]
    rooted = data_dir / candidate
    if rooted.exists() and rooted.is_file():
        return [rooted]
    return [path for path in sorted(data_dir.glob(data)) if path.is_file()]


def np_scalar(value: np.ndarray) -> object:
    arr = np.asarray(value)
    return arr.item() if arr.shape == () else arr.tolist()


def to_aeon_layout(x_raw: np.ndarray, n_channels: int) -> np.ndarray:
    """Return a 3D array as (n_cases, n_channels, n_timepoints)."""
    if x_raw.ndim != 3:
        raise ValueError(f"expected 3D X, got {x_raw.shape}")
    if x_raw.shape[1] == n_channels:
        return x_raw
    if x_raw.shape[2] == n_channels:
        return np.transpose(x_raw, (0, 2, 1))
    raise ValueError(f"cannot infer channel axis for X shape {x_raw.shape}")


def select_channels(
    x: np.ndarray,
    channels: list[str],
    mode: ChannelMode,
) -> tuple[np.ndarray, list[str]]:
    if mode == "bivariate":
        if len(channels) != 2:
            raise ValueError(f"expected 2 channels, got {channels}")
        return x, channels

    channel_key = "vo" if mode == "vo" else "il"
    matches = [idx for idx, name in enumerate(channels) if channel_key in name.lower()]
    if not matches:
        raise ValueError(f"cannot find {mode!r} channel in {channels}")
    idx = matches[0]
    return x[:, idx : idx + 1, :], [channels[idx]]


def load_dataset(
    path: Path,
    target: str,
    channel_mode: ChannelMode,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    if path.suffix.lower() != ".npz":
        raise ValueError(f"unsupported data format {path.suffix!r}; expected .npz")
    return load_npz_dataset(path, target, channel_mode)


def load_npz_dataset(
    path: Path,
    target: str,
    channel_mode: ChannelMode,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    npz = np.load(path, allow_pickle=True)
    required = {"X", "channels", target}
    missing = sorted(required.difference(npz.files))
    if missing:
        raise KeyError(f"{path} missing arrays: {missing}")

    channels = [str(x) for x in np.asarray(npz["channels"]).tolist()]
    x_raw = np.asarray(npz["X"])
    x = to_aeon_layout(x_raw, len(channels)).astype(np.float32, copy=False)
    x, selected_channels = select_channels(x, channels, channel_mode)

    y = np.asarray(npz[target])
    if len(y) != x.shape[0]:
        raise ValueError(f"{path} target length {len(y)} != X cases {x.shape[0]}")

    metadata = {
        "dataset": str(path),
        "channel_mode": channel_mode,
        "raw_shape": list(x_raw.shape),
        "aeon_shape": list(x.shape),
        "channels": selected_channels,
        "all_channels": channels,
    }
    for key in ["points_per_cycle", "noise_pct", "nominal_count"]:
        if key in npz.files:
            metadata[key] = np_scalar(npz[key])
    return x, y, metadata
