"""Metric helpers."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, classification_report, f1_score


def classification_summary(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }


__all__ = ["accuracy_score", "classification_report", "classification_summary", "f1_score"]
