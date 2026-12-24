"""Frozen long-gap files and paired CNN/MLP splits, independent of PyTorch."""

import numpy as np

from .features import features
from .io import js
from .paths import GAP_RUN, SCALE_RUN, STRATEGY_RUN
from .sampling import MIN_VISIBLE

D = STRATEGY_RUN / "details"
C = STRATEGY_RUN / "core_results"
OLD = SCALE_RUN / "details"


def save(name, data):
    js(D / name, data)


def load(key):
    with np.load(GAP_RUN / "details" / f"{key}.npz") as f:
        return dict(f)


def read(year):
    with np.load(D / f"raw{year}.npz") as f:
        valid = np.unpackbits(f["valid"], axis=1, count=775).reshape(-1, 31, 25).astype(bool)
        return f["x"], f["donors"], valid


def samples(mode, epoch=0):
    annual = []
    for yr in range(2014, 2018):
        if mode in ("calendar", "held"):
            with np.load(OLD / f"sample{yr}.npz") as p:
                annual.append([p[key][:5000] for key in ("x", "truth", "score")])
        else:
            x, donors, v = read(yr)
            visible = np.where(v[donors[:, epoch % 12]], x, np.nan)
            mask = np.isfinite(x[:, :, 12]) & ~np.isfinite(visible[:, :, 12])
            assert np.all(mask.sum(1) > 0) and np.all(
                np.isfinite(visible[:, :, 12]).sum(1) >= MIN_VISIBLE
            )
            annual.append([visible, x[:, :, 12], mask])
    return tuple(np.concatenate(a) for a in zip(*annual))


def split(name):
    if name == "dev":
        z = load(2018)
        x, m = z["visible"], z["score"]
        truth = np.zeros_like(m, dtype="f")
        truth[m] = z["y"]
        idx = z["idx"][:, 1]
    else:
        with np.load(OLD / "sample2018.npz") as p:
            x, truth, m, meta = [p[k] for k in ("x", "truth", "score", "meta")]
        idx = (meta[:, 0] // 30 * 50 + meta[:, 1] // 30)[np.where(m)[0]]
    raw, _ = features(x)
    stats = {
        "y": truth[m],
        "idx": idx,
        "cross": raw[:, :, 2][m],
        "same": raw[:, :, 1][m],
        "linear": raw[:, :, 0][m],
        "gap": raw[:, :, 3][m],
        "row": np.where(m)[0],
        "day": np.where(m)[1],
    }
    if name == "dev":
        np.testing.assert_allclose(
            stats["cross"], np.load(GAP_RUN / "details/pred_2018.npz")["simple"], atol=1e-6
        )
    else:
        np.testing.assert_allclose(
            stats["cross"], np.load(OLD / "held_predictions.npz")["cross"], atol=1e-6
        )
    return (x, truth, m), stats
