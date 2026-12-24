"""Read packed A/D masks and construct B1/B2 targets without loading any network."""

import numpy as np

from .features import time_bounds
from .observations import composite
from .paths import B
from .sampling import MIN_VISIBLE

CORE = slice(30, 61)


def view(yr, k=0, folder=B):
    with np.load(folder / f"{yr}.npz") as h:
        raw = h["raw"]
        meta = h["meta"]
        ds = h["donor"]
        mask = (
            np.unpackbits(
                h["valid"][ds[:, k % ds.shape[1]]], axis=1, count=int(np.prod(raw.shape[1:]))
            )
            .reshape(raw.shape)
            .astype(bool)
        )
    return apply_mask(raw, mask, meta)


def apply_mask(raw, mask, meta):
    """Only a visible target hidden on both donor orbits is a score."""
    x = np.where(mask, raw, -1)
    # Only evaluate dates where the donor has neither orbit, common to every input type.
    score = (raw[:, :, 12] >= 0).any(-1) & ~mask[:, :, 12].any(-1)
    score[:, :30] = score[:, 61:] = False
    assert not (x[:, :, 12][score] >= 0).any()
    assert ((x[:, CORE, 12] >= 0).any(-1).sum(1) >= MIN_VISIBLE).all()
    return raw, x, score, meta


def targets(raw, x, score, meta, *, stress=0):
    """Return masked inputs, daily [truth, score flag, gap length] and metadata.

    Stress trials hide 30 days in the center pixel or across all 25 pixels.
    """
    if stress not in (0, 30, "center"):
        raise ValueError("stress must be 0, 30 (outage) or 'center'")
    if stress:
        x = raw.copy()
        if stress == "center":
            x[:, 30:60, 12] = -1
        else:
            x[:, 30:60] = -1
        score = np.zeros_like(score)
        score[:, 30:60] = (raw[:, 30:60, 12] >= 0).any(-1)
        keep = (x[:, 15:76, 12] >= 0).any(2).sum(1) >= MIN_VISIBLE
        keep &= (x[:, CORE, 12] >= 0).any(2).sum(1) >= 1
        keep &= score.any(1)
        raw, x, score, meta = [a[keep] for a in [raw, x, score, meta]]
    truth = composite(raw[:, CORE, 12])
    mask = score[:, CORE]
    assert not (x[:, CORE, 12][mask] >= 0).any()
    obs = (x[:, CORE, 12] >= 0).any(-1)
    left, right = time_bounds(obs)
    gap = np.maximum(0, right - left - 1)
    label = np.stack((np.nan_to_num(truth), mask, gap), 2).astype("f")
    return x, label, meta
