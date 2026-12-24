"""Spatial blocks, buffer zones and balanced FY sample selection."""

import numpy as np

from .paths import PROTOCOL

SHAPE = (586, 1383)
MIN_VISIBLE = 5


def area(protocol=PROTOCOL):
    with np.load(protocol) as f:
        blocks = f["held_blocks"].astype(int)
        coords = f["coords"].astype(int)
        tr = coords[f["train_ids"]]
    train = np.ones(SHAPE, bool)
    hold = np.zeros(SHAPE, bool)
    for r, c in blocks * 30:
        train[max(0, r - 4) : r + 34, max(0, c - 4) : c + 34] = False
        hold[r + 4 : r + 26, c + 4 : c + 26] = True
    for r, c in tr:
        hold[max(0, r - 4) : r + 5, max(0, c - 4) : c + 5] = False
    for a in [train, hold]:
        a[:2] = a[-2:] = False
        a[:, :2] = a[:, -2:] = False
    return train, hold


def balanced(keys, rng):
    order = rng.permutation(len(keys))
    s = order[np.argsort(keys[order], kind="stable")]
    rank = np.arange(len(s))
    depth = rank - np.maximum.accumulate(np.where(np.r_[True, np.diff(keys[s]) != 0], rank, 0))
    return s[np.argsort(depth + rng.random(len(s)))]


def region(r, c):
    return (r // 147) * 6 + c // 231


def sample(x, allowed, n, rng, stamp):
    count = np.isfinite(x).sum(0)
    r, c = np.where(allowed & (count >= MIN_VISIBLE + 1))
    key = region(r, c) * 3 + np.digitize(count[r, c], [13, 22])
    k = balanced(key, rng)[:n]
    r, c = r[k], c[k]
    dr, dc = np.indices((5, 5)).reshape(2, -1) - 2
    windows = x[:, r[:, None] + dr, c[:, None] + dc].transpose(1, 0, 2)
    meta = np.column_stack((r, c, np.full(len(r), stamp), count[r, c], region(r, c)))
    return windows, meta


def draw_donors(obs, meta, rng, *, attempts):
    """Choose a different date and a non-overlapping 5x5 patch within a split.

    Single-series masks have shape [batch,time], dual masks [batch,time,orbit].
    On paired data, intersect orbit masks before counting remaining dates.
    """
    if obs.ndim not in (2, 3):
        raise ValueError("Expected a daily or per-orbit observation mask")
    daily = obs.any(-1) if obs.ndim == 3 else obs
    ids = np.full(len(obs), -1)
    for _ in range(attempts):
        i = np.flatnonzero(ids < 0)
        if not len(i):
            break
        b = rng.integers(0, len(obs), len(i))
        common = obs[i] & obs[b]
        if obs.ndim == 3:
            common = common.any(-1)
        hidden = (daily[i] & ~daily[b]).any(1)
        ok = hidden & (common.sum(1) >= MIN_VISIBLE) & (meta[i, 2] != meta[b, 2])
        ok &= np.max(abs(meta[i, :2] - meta[b, :2]), 1) > 4
        ids[i[ok]] = b[ok]
    return ids
