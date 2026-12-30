"""Ablation of the stage-3 learned fusion. No IF outputs or checkpoints at deployment."""

import numpy as np
import torch
from torch import nn

from ..adaptive import SCALES, prior_features
from ..observations import composite
from .adaptive import AdaptiveIF

# Remove normalized IF residual, neighbor estimate contrast, borrow estimate, raw IF residual.
KEEP = [i for i in range(45) if i not in (30, 31, 38, 40)]


def independent_features(raw):
    """Rebuild all 41 non-IF channels directly from masked orbit data."""
    scales = []
    for n in SCALES:
        start = (91 - n) // 2
        context, values = prior_features(composite(raw[:, start : start + n]))
        linear, _, local, offset = values[:, :, :4].transpose(2, 0, 1)
        z = np.concatenate(
            (context, values, (local - linear)[..., None], (offset - linear)[..., None]), axis=-1
        ).astype("f")
        z[context[:, :, 0] == 0] = 0
        assert np.isfinite(z).all()
        scales.append(z)
    return np.stack(scales, axis=2)


class NoResidual(AdaptiveIF):
    """Retrain with the old neighbor score but without IF output or its context."""

    def __init__(self, mode):
        super().__init__("learn")

    def forward(self, z):
        return super().forward(z, disable_if=True)


class SpatialFusion(nn.Module):
    """Support-gated multiscale MLP. Seven deterministic estimates, no deep backbone."""

    def __init__(self, mode="spatial"):
        super().__init__()
        # Pair the common initial parameters exactly with stage 3.
        original = AdaptiveIF("learn")
        self.gate = nn.Sequential(
            nn.Linear(30, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 12)
        )
        outputs = [0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13]
        with torch.no_grad():
            self.gate[0].weight.copy_(original.gate[0].weight[:, :30])
            self.gate[0].bias.copy_(original.gate[0].bias)
            self.gate[2].load_state_dict(original.gate[2].state_dict())
            self.gate[4].weight.copy_(original.gate[4].weight[outputs])
            self.gate[4].bias.copy_(original.gate[4].bias[outputs])
        self.register_buffer("logprior", original.logprior[outputs[:7]])
        self.register_buffer("scales", original.scales)

    def forward(self, z, diagnose=False):
        assert z.shape[-1] == 41
        h = self.gate(z[..., :30])
        valid = z[..., 0] > 0
        scale = torch.softmax(h[..., 11].masked_fill(~valid, -1e5), dim=-1) * valid
        mix = torch.softmax(h[..., :7] + self.logprior, dim=-1)
        value = (mix * z[..., 30:37]).sum(-1)
        value = value + (h[..., 7:11].tanh() * z[..., 37:] * self.scales).sum(-1)
        pred = (value * scale).sum(-1)
        return (pred, scale, mix) if diagnose else pred
