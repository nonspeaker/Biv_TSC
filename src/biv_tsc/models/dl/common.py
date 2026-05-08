from __future__ import annotations

import os
import random
import time
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


_DEVICE_INFO_PRINTED = False

def resolve_device(device: str | None = None, *, verbose: bool = True) -> torch.device:
    global _DEVICE_INFO_PRINTED
    if device:
        dev = torch.device(device)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if verbose and not _DEVICE_INFO_PRINTED:
        torch_version = getattr(torch, "__version__", "unknown")
        cuda_version = getattr(torch.version, "cuda", None) or "none"
        if dev.type == "cuda":
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
            try:
                gpu_count = torch.cuda.device_count()
            except Exception:
                gpu_count = -1
            print(
                f"torch device: cuda (torch={torch_version}, cuda={cuda_version}, "
                f"visible={visible}, count={gpu_count})"
            )
        else:
            print(f"torch device: cpu (torch={torch_version}, cuda={cuda_version}, cuda unavailable)")

        _DEVICE_INFO_PRINTED = True

    return dev


_TORCH_THREADS_SET = False

def set_torch_threads(n_jobs: int) -> None:
    global _TORCH_THREADS_SET
    if _TORCH_THREADS_SET:
        return
    threads = max(1, int(n_jobs)) if n_jobs != -1 else max(1, os_cpu_count())
    try:
        torch.set_num_threads(threads)
        if torch.cuda.is_available():
            torch.set_num_interop_threads(1)
        _TORCH_THREADS_SET = True
    except RuntimeError:
        # Already set or work started
        _TORCH_THREADS_SET = True


def os_cpu_count() -> int:
    try:
        import os

        return os.cpu_count() or 1
    except Exception:
        return 1


def as_3d_array(X) -> np.ndarray:
    if isinstance(X, np.ndarray):
        if X.ndim != 3:
            raise ValueError(f"Expected 3D ndarray, got shape {X.shape}")
        return np.asarray(X, dtype=np.float32)

    arr = [np.asarray(case, dtype=np.float32) for case in X]
    if not arr:
        raise ValueError("Empty collection")
    return np.stack(arr, axis=0)


def normalize_int_labels(y) -> np.ndarray:
    raw = np.asarray(y)
    if raw.size == 0:
        raise ValueError("Empty labels")

    try:
        as_float = raw.astype(np.float64)
    except Exception as exc:  # pragma: no cover - defensive conversion guard
        raise ValueError("Labels must be numeric and integer-like") from exc

    rounded = np.rint(as_float)
    if not np.allclose(as_float, rounded):
        raise ValueError("Labels contain non-integer values; expected integer class ids")

    return rounded.astype(np.int64)


def encode_labels(y) -> tuple[np.ndarray, np.ndarray]:
    y_int = normalize_int_labels(y)
    classes = np.unique(y_int)
    mapping = {int(label): idx for idx, label in enumerate(classes)}
    y_idx = np.array([mapping[int(label)] for label in y_int], dtype=np.int64)
    return y_idx, classes


def make_loader(X: np.ndarray, y_idx: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    x_tensor = torch.from_numpy(as_3d_array(X))
    y_tensor = torch.from_numpy(np.asarray(y_idx, dtype=np.int64))
    dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


@dataclass
class TrainResult:
    accuracy: float
    fit_seconds: float
    predict_seconds: float
    y_true: Optional[np.ndarray] = None
    y_pred: Optional[np.ndarray] = None


@dataclass
class TrainConfig:
    seed: int = 42
    device: str | None = None
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    base_filters: int = 64
    dropout: float = 0.2
    optimizer: str = "adamw"  # choices: adamw, adam, sgd
    momentum: float = 0.9     # for SGD
    betas: tuple[float, float] = (0.9, 0.999) # for Adam/AdamW


def _train_config_keys() -> set[str]:
    return set(TrainConfig.__dataclass_fields__.keys())


def train_config_from_dict(data: dict[str, object], *, base: TrainConfig | None = None) -> TrainConfig:
    cfg = base or TrainConfig()
    unknown = sorted(set(data.keys()) - _train_config_keys())
    if unknown:
        raise ValueError(f"Unknown training config keys: {unknown}")
    clean = dict(data)
    if "betas" in clean:
        clean["betas"] = tuple(float(v) for v in clean["betas"])
    return replace(cfg, **clean)


def load_train_config(path: str | Path, *, base: TrainConfig | None = None) -> TrainConfig:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Train config not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("Train config must be a JSON object")
    return train_config_from_dict(raw, base=base)


def apply_train_config_overrides(cfg: TrainConfig, overrides: dict[str, object]) -> TrainConfig:
    clean = {k: v for k, v in overrides.items() if v is not None}
    if not clean:
        return cfg
    return train_config_from_dict(clean, base=cfg)


def train_config_to_dict(cfg: TrainConfig) -> dict[str, object]:
    return asdict(cfg)


def train_torch_classifier(
    model: nn.Module,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    *,
    cfg: TrainConfig | None = None,
    seed: int = 42,
    device: str | None = None,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.0,
    verbose: bool = False,
) -> TrainResult:
    cfg = cfg or TrainConfig(
        seed=seed,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
    )

    set_torch_seed(cfg.seed)
    dev = resolve_device(cfg.device, verbose=False)
    model = model.to(dev)

    ytr_idx, classes = encode_labels(ytr)
    yte_int = normalize_int_labels(yte)
    class_to_idx = {int(label): idx for idx, label in enumerate(classes)}
    missing = sorted(set(int(v) for v in np.unique(yte_int)) - set(class_to_idx.keys()))
    if missing:
        raise ValueError(f"Test labels not seen in training labels: {missing}")
    yte_idx = np.array([class_to_idx[int(label)] for label in yte_int], dtype=np.int64)

    train_loader = make_loader(Xtr, ytr_idx, batch_size=cfg.batch_size, shuffle=True)
    xte_tensor = torch.from_numpy(as_3d_array(Xte)).to(dev)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    
    opt_name = cfg.optimizer.lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=cfg.momentum)
    else:
        raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")

    t0 = time.time()
    model.train()
    for epoch in range(cfg.epochs):
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        if verbose and ((epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == cfg.epochs):
            avg_loss = total_loss / max(1, len(train_loader.dataset))
            print(f"epoch={epoch+1:03d} loss={avg_loss:.4f}")
    fit_s = time.time() - t0

    t1 = time.time()
    model.eval()
    with torch.no_grad():
        logits = model(xte_tensor)
        pred_idx = logits.argmax(dim=1).cpu().numpy()
    pred_s = time.time() - t1

    pred_labels = classes[pred_idx].astype(np.int64)
    acc = float(np.mean(pred_idx == yte_idx))
    return TrainResult(acc, fit_s, pred_s, y_true=yte_int, y_pred=pred_labels)
