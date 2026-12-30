"""CNN + ModernTCN backbone and the two residual training adapters."""

import torch
from torch import nn

from official_moderntcn.model import ModernTCN


def architecture(n_steps):
    # Single-stage, no temporal downsampling; daily positions are preserved.
    # The upstream constructor always creates four downsample entries, hence
    # dims/dw_dims need four values even though only stage 0 is used.
    return {
        "task_name": "imputation",
        "patch_size": 1,
        "patch_stride": 1,
        "stem_ratio": 1,
        "downsample_ratio": 2,
        "ffn_ratio": 1,
        "num_blocks": [1],
        "large_size": [31],
        "small_size": [5],
        "dims": [32, 32, 32, 32],
        "dw_dims": [32, 32, 32, 32],
        "nvars": 1,
        "small_kernel_merged": False,
        "backbone_dropout": 0.1,
        "head_dropout": 0.1,
        "use_multi_scale": False,
        "revin": True,
        "affine": False,
        "subtract_last": False,
        "freq": "h",
        "seq_len": n_steps,
        "c_in": 1,
        "individual": False,
        "target_window": 0,
    }


class CNNModernTCN(nn.Module):
    """Per-day, explicit 3x3 convolutions -> 8 latent series -> ModernTCN.

    Missing values are zeroed after visible-only normalization; mask is the
    second image channel. Output is in the same global-normalized VSM units.
    Shared per-window scalar normalization avoids dividing empty latent masks.
    This tests the package of CNN encoding + explicit mask encoding; it is not
    a parameter-matched geometry-only ablation.
    """

    def __init__(self, patch_side=3, n_steps=31):
        super().__init__()
        if patch_side not in (3, 5):
            raise ValueError("CNN patch side must be 3 or 5")
        self.patch_side = patch_side
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 8, 3, padding=1), nn.GELU()
        )
        config = architecture(n_steps)
        config.update(nvars=8, c_in=8, revin=False)
        self.temporal = ModernTCN(**config)
        self.readout = nn.Linear(8, 1)

    def forward(self, values, visible):
        b, t, c = values.shape
        side = self.patch_side
        if c != side * side:
            raise ValueError("Unexpected CNN input grid")
        safe = torch.where(visible, values, torch.zeros_like(values))
        count = visible.sum(dim=(1, 2), keepdim=True).clamp_min(1)
        mean = (safe.sum(dim=(1, 2), keepdim=True) / count).detach()
        centered = torch.where(visible, safe - mean, torch.zeros_like(values))
        scale = ((centered.square().sum(dim=(1, 2), keepdim=True) / count) + 1e-5).sqrt().detach()
        scale = scale.clamp_min(0.1)
        image = torch.stack((centered / scale, visible.to(values.dtype)), dim=2).reshape(
            b * t, 2, side, side
        )
        center = side // 2
        features = self.spatial(image)[:, :, center, center].reshape(b, t, 8)
        features = self.temporal(features.transpose(1, 2), mask=None)
        return self.readout(features).squeeze(-1) * scale[:, 0, :] + mean[:, 0, :]


class Residual(nn.Module):
    def __init__(self, kind, n_steps=31):
        super().__init__()
        self.kind = kind
        self.net = CNNModernTCN(5, n_steps)
        if kind == "features":
            self.extra = nn.Linear(9, 8, bias=False)
            nn.init.zeros_(self.extra.weight)

    def forward(self, x, v, extra, base):
        n = v.sum((1, 2), keepdim=True).clamp_min(1)
        m = x.sum((1, 2), keepdim=True) / n
        centered = torch.where(v, x - m, 0.0)
        s = (
            ((centered.square().sum((1, 2), keepdim=True) / n) + 1e-5 * 0.14**2)
            .sqrt()
            .clamp_min(0.014)
        )
        img = torch.stack((centered / s, v.float()), dim=2).reshape(-1, 2, 5, 5)
        f = self.net.spatial(img)[:, :, 2, 2].reshape(len(x), x.shape[1], 8)
        if self.kind == "features":
            f = f + self.extra(extra)
        t = self.net.temporal(f.transpose(1, 2), mask=None)
        return base + self.net.readout(t).squeeze(-1) * s[:, 0, :]


class CNN(Residual):
    def __init__(self):
        super().__init__("standard")

    def forward(self, x, v, base):
        return super().forward(x, v, None, base)
