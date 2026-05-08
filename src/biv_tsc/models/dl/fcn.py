from __future__ import annotations

import torch
import torch.nn as nn


class FCNClassifier(nn.Module):
    """FCN for univariate time-series classification."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        base_filters: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, base_filters, kernel_size=8, padding=4, bias=True),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(),
            nn.Conv1d(base_filters, base_filters * 2, kernel_size=5, padding=2, bias=True),
            nn.BatchNorm1d(base_filters * 2),
            nn.ReLU(),
            nn.Conv1d(base_filters * 2, base_filters * 2, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm1d(base_filters * 2),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(base_filters * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)
