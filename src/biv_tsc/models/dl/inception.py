from __future__ import annotations

import torch
import torch.nn as nn


class InceptionBlock1D(nn.Module):
    """Inception-style 1D block with parallel temporal convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, int, int] = (9, 19, 39),
        bottleneck_channels: int = 32,
        use_bottleneck: bool = True,
    ) -> None:
        super().__init__()
        if out_channels <= 0:
            raise ValueError(f"out_channels must be positive, got {out_channels}")

        hidden_channels = bottleneck_channels if use_bottleneck and in_channels > 1 else in_channels
        self.bottleneck = (
            nn.Conv1d(in_channels, hidden_channels, kernel_size=1, bias=False)
            if hidden_channels != in_channels
            else nn.Identity()
        )

        self.branches = nn.ModuleList(
            [
                nn.Conv1d(hidden_channels, out_channels, kernel_size=k, padding=k // 2, bias=False)
                for k in kernel_sizes
            ]
        )
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
        )
        self.norm = nn.BatchNorm1d(out_channels * (len(kernel_sizes) + 1))
        self.act = nn.ReLU()

    @property
    def output_channels(self) -> int:
        return self.norm.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        outputs = [branch(z) for branch in self.branches]
        outputs.append(self.pool_branch(x))
        return self.act(self.norm(torch.cat(outputs, dim=1)))


class InceptionTimeClassifier(nn.Module):
    """Compact InceptionTime-style classifier for univariate or multivariate series."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        num_blocks: int = 3,
        out_channels: int = 32,
        bottleneck_channels: int = 32,
        kernel_sizes: tuple[int, int, int] = (9, 19, 39),
        dropout: float = 0.1,
        residual: bool = True,
    ) -> None:
        super().__init__()
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")

        blocks = []
        shortcuts = []
        channels = input_channels
        for _ in range(num_blocks):
            block = InceptionBlock1D(
                channels,
                out_channels=out_channels,
                kernel_sizes=kernel_sizes,
                bottleneck_channels=bottleneck_channels,
                use_bottleneck=True,
            )
            blocks.append(block)
            next_channels = block.output_channels
            if residual and channels != next_channels:
                shortcuts.append(
                    nn.Sequential(
                        nn.Conv1d(channels, next_channels, kernel_size=1, bias=False),
                        nn.BatchNorm1d(next_channels),
                    )
                )
            else:
                shortcuts.append(nn.Identity())
            channels = next_channels

        self.blocks = nn.ModuleList(blocks)
        self.shortcuts = nn.ModuleList(shortcuts)
        self.use_residual = bool(residual)
        self.act = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block, shortcut in zip(self.blocks, self.shortcuts):
            residual = shortcut(x)
            x = block(x)
            if self.use_residual:
                x = self.act(x + residual)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)
