"""A small ConvLSTM that outputs a level for several horizons, plus a plain baseline.

ConvLSTM = an LSTM whose gates are convolutions, so it keeps the picture layout (the 18x32 grid).
"""
from __future__ import annotations

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden: int, kernel: int = 3):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(in_channels + hidden, 4 * hidden, kernel, padding=kernel // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = torch.chunk(self.gates(torch.cat([x, h], dim=1)), 4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class CrowdConvLSTM(nn.Module):
    """x: (B, T, C, H, W) -> logits (B, n_heads, n_classes). One head per horizon."""

    def __init__(self, in_channels: int = 3, hidden: tuple[int, ...] = (16, 16), n_heads: int = 4,
                 n_classes: int = 3, dropout: float = 0.3, pool: int = 2):
        super().__init__()
        self.pool = pool  # average-pool the 18x32 grid by this factor first (4x cheaper at pool=2)
        sizes = (in_channels,) + tuple(hidden)
        self.cells = nn.ModuleList(ConvLSTMCell(sizes[i], sizes[i + 1]) for i in range(len(hidden)))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden[-1], n_heads * n_classes)
        self.n_heads, self.n_classes = n_heads, n_classes

    def forward(self, x):
        if self.pool > 1:
            b0, t0, c0, h0, w0 = x.shape
            x = nn.functional.avg_pool2d(x.reshape(b0 * t0, c0, h0, w0), self.pool)
            x = x.view(b0, t0, c0, x.shape[-2], x.shape[-1])
        b, t, _, height, width = x.shape
        states = [(x.new_zeros(b, c.hidden, height, width), x.new_zeros(b, c.hidden, height, width))
                  for c in self.cells]
        for step in range(t):
            inp = x[:, step]
            for k, cell in enumerate(self.cells):
                states[k] = cell(inp, states[k])
                inp = states[k][0]
        last = states[-1][0]
        pooled = torch.cat([last.mean(dim=(2, 3)), last.amax(dim=(2, 3))], dim=1)
        return self.out(self.drop(pooled)).view(b, self.n_heads, self.n_classes)


def summary_features(window) -> torch.Tensor:
    """Hand-made numbers per window for the simple baseline.  window: (B, T, 3, H, W), UNscaled."""
    density, fx, fy = window[:, :, 0], window[:, :, 1], window[:, :, 2]
    total = density.sum(dim=(2, 3))                       # people per step
    speed = torch.sqrt(fx ** 2 + fy ** 2).mean(dim=(2, 3))  # mean flow size per step
    busy = density.amax(dim=(2, 3))                       # most crowded cell per step
    parts = [total.mean(1), total.std(1), total[:, -1] - total[:, 0],
             speed.mean(1), speed.std(1), speed[:, -1] - speed[:, 0], speed.amax(1),
             busy.mean(1), busy.amax(1), fx.abs().mean(dim=(1, 2, 3)), fy.abs().mean(dim=(1, 2, 3))]
    return torch.stack(parts, dim=1)


class LogisticBaseline(nn.Module):
    """Linear model on summary_features: no ConvLSTM, no picture layout."""

    def __init__(self, n_features: int = 11, n_heads: int = 4, n_classes: int = 3):
        super().__init__()
        self.linear = nn.Linear(n_features, n_heads * n_classes)
        self.n_heads, self.n_classes = n_heads, n_classes

    def forward(self, features):
        return self.linear(features).view(len(features), self.n_heads, self.n_classes)
