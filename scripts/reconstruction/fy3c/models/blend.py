"""Adaptive MLP for the four FY-only estimates and two temporal offsets."""

import torch
from torch import nn

from ..features import CONTEXT_SIZE, LINEAR


class Blend(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(CONTEXT_SIZE, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 6)
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, p):
        c = p[:, :, CONTEXT_SIZE:LINEAR]
        g = self.gate(p[:, :, :CONTEXT_SIZE])
        mix = torch.softmax(g[:, :, :4] + p.new_tensor([1.5, 0.0, -1.0, -2.0]), dim=2)
        change = (c[:, :, :3] * mix[:, :, :3]).sum(2)
        time = (
            0.35 * torch.tanh(g[:, :, 4]) * c[:, :, 3] + 0.25 * torch.tanh(g[:, :, 5]) * c[:, :, 4]
        )
        return p[:, :, LINEAR] + change + time
