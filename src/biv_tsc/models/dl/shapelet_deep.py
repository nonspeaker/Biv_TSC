from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShapeletDeepClassifier(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        shapelet_length: int = 11,
        num_shapelets: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.shapelet_length = shapelet_length
        self.num_shapelets = num_shapelets
        self.shapelets = nn.Parameter(torch.empty(num_shapelets, input_channels, shapelet_length))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_shapelets, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.shapelets, mean=0.0, std=0.05)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = F.conv1d(
            x.pow(2),
            torch.ones(
                self.num_shapelets,
                x.size(1),
                self.shapelet_length,
                device=x.device,
                dtype=x.dtype,
            ),
        )
        cross = F.conv1d(x, self.shapelets)
        shapelet_sq = self.shapelets.pow(2).sum(dim=(1, 2)).view(1, -1, 1)
        dist = x_sq - 2.0 * cross + shapelet_sq
        features = dist.min(dim=-1).values
        features = self.dropout(features)
        return self.classifier(features)
