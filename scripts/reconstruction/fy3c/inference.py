"""Shared frozen MLP prior, residual checkpoint loading and batch prediction."""

import numpy as np
import torch

from .features import CROSS_DELTA, LINEAR, encode
from .models.blend import Blend
from .models.residual import model_for
from .observations import composite
from .paths import STRATEGY_RUN, B
from .runtime import DEVICE, SEEDS, guard
from .sampling import MIN_VISIBLE
from .windows import CORE

MLP_DIR = STRATEGY_RUN / "details"


def reconstruct(x, models):
    """Offline 31 x 25 windows. Preserve observed values and require 5 anchors."""
    result = x[:, :, 12].copy()
    ok = np.isfinite(result).sum(1) >= MIN_VISIBLE
    if ok.any():
        features = torch.as_tensor(encode(x[ok]), device=next(models[0].parameters()).device)
        with torch.no_grad():
            p = torch.stack([net(features) for net in models]).mean(0).cpu().numpy()
        result[ok] = np.where(np.isfinite(result[ok]), result[ok], p)
    return result


def restore(row, kind, *, folder=MLP_DIR, device=DEVICE):
    """Load the named strategy checkpoint, including its state_dict wrapper."""
    if kind == "blend":
        model = Blend()
    elif kind == "cnn":
        from .models.cnn import CNN

        model = CNN()
    else:
        raise ValueError(f"Unknown strategy: {kind}")
    ck = torch.load(folder / (row["name"] + ".pt"), map_location=device, weights_only=True)
    model.to(device).load_state_dict(ck["state_dict"])
    return model.eval()


def load_blends(folder=MLP_DIR, seeds=SEEDS):
    return [
        restore({"name": f"blend_{seed}"}, "blend", folder=folder, device="cpu") for seed in seeds
    ]


@torch.no_grad()
def prior_batch(core, models):
    """Return linear, cross-day and ensemble MLP estimates for one CPU batch."""
    z = torch.from_numpy(encode(composite(core)))
    mean = torch.stack([model(z) for model in models]).mean(0)
    return torch.stack([z[:, :, LINEAR], z[:, :, LINEAR] + z[:, :, CROSS_DELTA], mean], 2)


def prior(x):
    models = load_blends()
    return np.concatenate(
        [prior_batch(x[i : i + 256, CORE], models).numpy() for i in range(0, len(x), 256)]
    )


def stored(tag, seed=SEEDS[0], *, folder=B, device=DEVICE):
    net = model_for(tag, device)
    net.load_state_dict(
        torch.load(folder / f"{tag}_{seed}.pt", map_location=device, weights_only=True)
    )
    return net.eval()


@torch.no_grad()
def predict(net, dev):
    net.eval()
    device = next(net.parameters()).device
    out = []
    for k in range(0, len(dev[0]), 64):
        if device.type == "cuda":
            guard()
        x, b = (a[k : k + 64].to(device) for a in dev[:2])
        out.append(net(x, b).cpu().numpy())
    return np.concatenate(out)


@torch.inference_mode()
def forecast(nets, mlps, x):
    """Predict the central 31 days from paired int16 orbits, using frozen models."""
    if not nets or not mlps:
        raise ValueError("Both residual and MLP checkpoints are required")
    device = next(nets[0].parameters()).device
    if any(model.days != 31 for model in nets):
        raise ValueError("Daily forecast requires a 31-day model")
    b = prior_batch(x, mlps)
    # For a 31-day IF, the only data accessed are the inner 31 dates.
    batch = torch.full((len(x), 91, 25, 2), -1, dtype=torch.int16, device=device)
    batch[:, CORE] = torch.as_tensor(x, device=device)
    pred = []
    b = b.to(device)
    for model in nets:
        if device.type == "cuda":
            guard()
        pred.append(model(batch, b))
    return torch.stack(pred).mean(0).cpu().numpy(), b[:, :, 2].cpu().numpy()
