"""Prepare identical model inputs for training and scoring."""

import numpy as np
import torch

from .inference import prior
from .paths import B
from .windows import targets, view


def prepare(y, k, stress=0):
    x, label, meta = targets(*view(y, k), stress=stress)
    return x, prior(x), label, meta


def tensor(data):
    return [torch.from_numpy(q) for q in data[:3]]


def epochdata(k):
    tag = B / f"view{k % 4}.npz"
    if not tag.exists():
        z = [prepare(y, k) for y in range(2014, 2018)]
        np.savez(tag, **{str(i): np.concatenate(a) for i, a in enumerate(zip(*z)) if i < 3})
    with np.load(tag) as h:
        return tensor([h[str(i)] for i in range(3)])
