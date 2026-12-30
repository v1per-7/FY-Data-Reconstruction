"""Three window policies sharing the same support-conditioned MLP architecture."""

import torch
from torch import nn


class AdaptiveIF(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in ["fixed", "rule", "learn"]
        self.mode = mode
        self.gate = nn.Sequential(
            nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 14)
        )
        nn.init.zeros_(self.gate[-1].bias)
        nn.init.normal_(self.gate[-1].weight, std=0.01)
        self.register_buffer("logprior", torch.tensor([-1.0, 0.0, 0.5, 0.5, 0.2, 0.5, -0.5, 1.0]))
        self.register_buffer("scales", torch.tensor([0.45, 0.35, 0.20, 0.20]))

    def forward(self, z, diagnose=False, disable_if=False):
        """[batch,day,scale,features]. The caller drops days without any center support."""
        if self.mode == "fixed":
            z = z[:, :, -1:]
        f = z[..., :32]
        v = z[..., 32:]
        if disable_if:
            f = f.clone()
            f[..., 30] = 0
        h = self.gate(f)
        valid = f[..., 0] > 0
        if self.mode == "learn":
            alpha = torch.softmax(h[..., 13].masked_fill(~valid, -1e5), dim=-1) * valid
        else:
            # Prefer the shortest bracketed scale with at least two calibrated neighbors.
            # If none qualifies, use all 91 days.
            ready = valid & (f[..., 1] > 0) & (f[..., 2] >= 2 / 24)
            prefer = torch.where(
                ready.any(-1),
                ready.float().argmax(-1),
                ready.new_full(ready.shape[:-1], ready.shape[-1] - 1, dtype=torch.long),
            )
            alpha = torch.nn.functional.one_hot(prefer, valid.shape[-1]).float() * valid
        mixture = torch.softmax(h[..., :8] + self.logprior, dim=-1)
        value = (v[..., :8] * mixture).sum(-1)
        residual = torch.tanh(h[..., 8]) * v[..., 8] if not disable_if else torch.zeros_like(value)
        value = value + residual + (torch.tanh(h[..., 9:13]) * v[..., 9:] * self.scales).sum(-1)
        pred = (value * alpha).sum(-1)
        if diagnose:
            return pred, alpha, (alpha * residual).sum(-1), mixture
        return pred
