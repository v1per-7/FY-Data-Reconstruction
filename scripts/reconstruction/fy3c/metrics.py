"""Point MAE and paired intervals resampled by pixel or spatial block."""

import numpy as np

LONG_GAP_DAYS = 7


def interval(delta, pixels):
    _, k = np.unique(pixels, return_inverse=True)
    n, e = np.bincount(k), np.bincount(k, weights=delta)
    j = np.random.default_rng(20261213).integers(len(n), size=(2000, len(n)))
    return np.quantile(e[j].sum(1) / n[j].sum(1), [0.025, 0.975])


def metrics(p, s):
    j = s["gap"] >= LONG_GAP_DAYS
    err = abs(p.astype(float) - s["y"])
    diff = err - abs(s["cross"].astype(float) - s["y"])
    ci = interval(diff[j], s["idx"][j])
    return {
        "mae": err.mean(),
        "long": err[j].mean(),
        "delta": diff[j].mean(),
        "ci": ci,
        "enough": bool(
            ci[1] < 0
            and diff[j].mean() <= -0.02 * abs(s["cross"][j] - s["y"][j]).mean()
            and diff.mean() <= 0
        ),
    }
