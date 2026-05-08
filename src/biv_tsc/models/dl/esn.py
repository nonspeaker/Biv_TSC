from __future__ import annotations

import torch
import torch.nn as nn


class ESNClassifier(nn.Module):
    """Echo State Network classifier with a fixed reservoir and trainable readout."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        reservoir_size: int = 256,
        spectral_radius: float = 0.9,
        input_scale: float = 0.5,
        leak_rate: float = 0.3,
        sparsity: float = 0.9,
        reservoir_bias: float = 0.0,
        dropout: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if reservoir_size <= 0:
            raise ValueError(f"reservoir_size must be positive, got {reservoir_size}")
        if not (0.0 < leak_rate <= 1.0):
            raise ValueError(f"leak_rate must be in (0, 1], got {leak_rate}")
        if not (0.0 <= sparsity < 1.0):
            raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")

        self.reservoir_size = int(reservoir_size)
        self.leak_rate = float(leak_rate)

        gen = torch.Generator()
        gen.manual_seed(int(seed))

        w_in = (torch.rand(self.reservoir_size, input_channels, generator=gen) * 2.0 - 1.0) * float(input_scale)
        w_res = torch.rand(self.reservoir_size, self.reservoir_size, generator=gen) * 2.0 - 1.0
        keep = torch.rand(self.reservoir_size, self.reservoir_size, generator=gen) >= float(sparsity)
        w_res = w_res * keep

        radius = torch.linalg.eigvals(w_res).abs().max().real
        if float(radius) > 0.0:
            w_res = w_res * (float(spectral_radius) / radius)

        bias = torch.full((self.reservoir_size,), float(reservoir_bias))
        self.register_buffer("w_in", w_in)
        self.register_buffer("w_res", w_res)
        self.register_buffer("reservoir_bias", bias)

        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(self.reservoir_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, channels, time]
        batch_size = x.shape[0]
        state = x.new_zeros(batch_size, self.reservoir_size)
        seq = x.transpose(1, 2)

        for xt in seq.unbind(dim=1):
            candidate = torch.tanh(xt @ self.w_in.T + state @ self.w_res.T + self.reservoir_bias)
            state = (1.0 - self.leak_rate) * state + self.leak_rate * candidate

        return self.readout(self.dropout(state))
