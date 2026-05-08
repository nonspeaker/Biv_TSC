from __future__ import annotations

import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.2) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class PatchCNNClassifier(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        patch_size: int = 11,
        patch_stride: int = 4,
        d_model: int = 96,
        num_blocks: int = 3,
        head_hidden: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_norm = nn.InstanceNorm1d(input_channels, affine=True)
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, d_model, kernel_size=patch_size, stride=patch_stride, padding=patch_size // 2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.backbone = nn.Sequential(*[ResidualConvBlock(d_model, dropout=dropout) for _ in range(num_blocks)])
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = self.stem(x)
        x = self.backbone(x)
        avg = self.avg_pool(x).squeeze(-1)
        mx = self.max_pool(x).squeeze(-1)
        x = torch.cat([avg, mx], dim=1)
        return self.head(x)
