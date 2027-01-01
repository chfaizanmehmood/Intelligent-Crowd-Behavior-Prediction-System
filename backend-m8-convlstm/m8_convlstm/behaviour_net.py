"""Shared ConvLSTM and logistic baseline for both Kaggle training and CPU inference."""
import numpy as np
import torch

HORIZONS = (3, 5, 10)
FLOW = 100.0


def make_net(hidden, kinds):
    import torch
    from torch import nn
    from m8_convlstm.model import ConvLSTMCell

    class Net(nn.Module):
        def __init__(self, hidden):
            super().__init__(); self.a, self.b = ConvLSTMCell(3, hidden), ConvLSTMCell(hidden, hidden)
            self.out = nn.Sequential(nn.Conv2d(hidden + 3, 32, 3), nn.ReLU(), nn.Dropout2d(.1), nn.Conv2d(32, kinds * len(HORIZONS), 1))   # 9x16 -> 7x14 blocks

            nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)      # start exactly at the simple method

        def forward(self, x, simple):
            x = torch.cat([x[:, :, :1], x[:, :, 1:] * FLOW], 2); z = x.new_zeros(len(x), self.a.hidden, *x.shape[-2:]); s, q = (z, z), (z, z)
            for t in range(x.shape[1]): s = self.a(x[:, t], s); q = self.b(s[0], q)
            return self.out(torch.cat([q[0], x[:, -1]], 1)).view(len(x), len(HORIZONS), kinds, 7, 14) + simple
    return Net(hidden)


def simple_numbers(x):
    """Hand-made numbers of every block for the simple method. x (N, T, 3, 9, 16) -> (N, 7, 14, numbers)"""
    view = np.lib.stride_tricks.sliding_window_view; box = lambda a: view(a, (3, 3), (-2, -1)).sum((-1, -2))
    d, u, v = x[:, :, 0], x[:, :, 1] * FLOW * 16 / 9, x[:, :, 2] * FLOW
    now, old = slice(-3, None), slice(-11, -8); people = lambda s: box(d[:, s].mean(1)); speed = lambda s: box((d * np.hypot(u, v))[:, s].mean(1)) / (people(s) + .5)
    wide = view(np.pad(d[:, now].mean(1), ((0, 0), (1, 1), (1, 1))), (5, 5), (-2, -1)).sum((-1, -2)); total = np.broadcast_to(d[:, now].mean(1).sum((1, 2))[:, None, None], wide.shape)
    n, s = people(now), speed(now); mix = 1 - np.hypot(box((d * u)[:, now].mean(1)), box((d * v)[:, now].mean(1))) / (box((d * np.hypot(u, v))[:, now].mean(1)) + 1e-3)
    grow = total - d[:, old].mean(1).sum((1, 2))[:, None, None]
    return np.stack([n, s, n * s, n - people(old), s - speed(old), wide - n, total, grow, mix, mix * n, n ** 2, s ** 2], -1)


class Baseline:
    """Store both the twelve feature scales and the fitted logistic coefficients."""

    def __init__(self, mean, std, weight, bias):
        self.mean, self.std = mean, std
        self.weight, self.bias = weight, bias

    @torch.no_grad()
    def __call__(self, x):
        features = torch.from_numpy(simple_numbers(x)).float()
        logits = torch.nn.functional.linear((features - self.mean) / self.std, self.weight, self.bias)
        return logits.view(len(x), 7, 14, len(HORIZONS), -1).permute(0, 3, 4, 1, 2)
