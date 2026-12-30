"""Frozen comparisons and explicit missing-prior fallback for the support study."""

import numpy as np
import torch

from .features import time_bounds
from .inference import load_blends, prior_batch, restore, stored
from .models.cnn import CNNModernTCN
from .observations import composite
from .paths import BENCHMARK
from .runtime import DEVICE, guard


def bases(v):
    """Interpolate from nearest observations. Use one-sided persistence at edges."""
    ok = np.isfinite(v)
    n = v.shape[1]
    t = np.arange(n)[None, :, None]
    pair = ok & ok[:, :, 12:13]
    l, r = time_bounds(pair)
    a = np.where(l < 0, r, l).clip(0, n - 1)
    b = np.where(r == n, l, r).clip(0, n - 1)
    safe = np.nan_to_num(v)
    low = np.take_along_axis(safe, a, 1)
    high = np.take_along_axis(safe, b, 1)
    bg = low + (high - low) * (t - a) / np.maximum(1, b - a)
    lin = bg[:, :, 12]
    lin[~ok[:, :, 12].any(1)] = np.nan
    valid = ok & (pair.sum(1, keepdims=True) >= 2)
    valid[:, :, 12] = False
    count = valid.sum(2)
    change = np.where(valid, v - bg, 0).sum(2) / count.clip(1)
    return lin.astype("f"), (lin + change).astype("f"), count


def inputs(x, mlps):
    """Retain MLP on supported rows. With no core anchor use 91-day linear."""
    v = composite(x)
    center = np.isfinite(v[:, :, 12])
    take = center[:, 30:61].any(1)
    lin, same, count = bases(v)
    b = np.stack([lin[:, 30:61], same[:, 30:61], lin[:, 30:61]], -1)
    if take.any():
        b[take] = prior_batch(x[take, 30:61], mlps).numpy()
    left, right = time_bounds(center)
    gap = (right - left - 1)[:, 30:61].clip(0)
    return b, gap, center.sum(1), center[:, 30:61].sum(1)


class Frozen:
    def __init__(self):
        p = BENCHMARK / "details/cnn_0_seed20261026/best_model.pt"
        ck = torch.load(p, map_location="cpu", weights_only=True)
        self.mean, self.std = ck["mean"], ck["std"]
        self.cnn = CNNModernTCN(5)
        self.cnn.load_state_dict({k.removeprefix("model."): v for k, v in ck["state_dict"].items()})
        self.cnn.to(DEVICE).eval()
        self.cr = restore({"name": "dynamic_20261026"}, "cnn")
        self.mlps = load_blends()
        self.models = {
            key: stored(tag)
            for key, tag in [
                ("IF31", "IF_2_5_31"),
                ("IF61", "IF_2_5_61"),
                ("IF91", "IF_2_5_91"),
                ("T1", "T1_2_5_31"),
            ]
        }

    @torch.no_grad()
    def batch(self, x):
        guard()
        v = composite(x)
        out = {}
        for n in [31, 61, 91]:
            k = (91 - n) // 2
            l, s, q = bases(v[:, k : k + n])
            core = slice(30 - k, 61 - k)
            out["linear" + str(n)] = l[:, core]
            out["same" + str(n)] = s[:, core]
            out["qual" + str(n)] = q[:, core]
        v = v[:, 30:61]
        ok = np.isfinite(v)
        take = ok[:, :, 12].any(1)
        anyobs = ok.any((1, 2))
        t = lambda a: torch.as_tensor(a, device=DEVICE)
        a = t(np.nan_to_num(v))
        m = t(ok)
        val = self.cnn(torch.where(m, (a - self.mean) / self.std, 0), m)
        out["CNN"] = (val * self.std + self.mean).cpu().numpy()
        out["CNN"][~anyobs] = np.nan
        for key in ["CR", *self.models]:
            out[key] = np.full((len(x), 31), np.nan, "f")
        if take.any():
            b = prior_batch(x[take, 30:61], self.mlps).to(DEVICE)
            out["CR"][take] = self.cr(a[take], m[take], b[:, :, 1]).cpu().numpy()
            xx = t(x[take])
            for key, net in self.models.items():
                guard()
                out[key][take] = net(xx, b).cpu().numpy()
        return out

    def predict(self, x):
        rows = [self.batch(x[k : k + 64]) for k in range(0, len(x), 64)]
        return {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
