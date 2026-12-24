"""31-day baseline features for the residual CNN and adaptive MLP."""

import numpy as np

# Stable column layout of encode(), also used by historical checkpoints.
CONTEXT_SIZE = 18
CROSS_DELTA = 18
LINEAR = 23
GAP_FRACTION = 10


def linear_interpolation(x: np.ndarray) -> np.ndarray:
    result = np.full(x.shape, np.nan, dtype=np.float32)
    steps = np.arange(x.shape[1])
    for sample in range(x.shape[0]):
        valid = np.isfinite(x[sample, :, 0])
        if valid.any():
            result[sample, :, 0] = np.interp(steps, steps[valid], x[sample, valid, 0])
    return result


def time_bounds(visible, *, axis=1, select=None):
    """Last/next observed day. Use -1 and length at open edges.

    For full grids, retain only the selected dates to limit memory usage.
    """
    days = visible.shape[axis]
    shape = [1] * visible.ndim
    shape[axis] = days
    t = np.arange(days).reshape(shape)
    left = np.maximum.accumulate(np.where(visible, t, -1), axis=axis)
    if select is not None:
        left = np.take(left, select, axis=axis)
    rev = np.flip(np.where(visible, t, days), axis=axis)
    right = np.flip(np.minimum.accumulate(rev, axis=axis), axis=axis)
    if select is not None:
        right = np.take(right, select, axis=axis)
    return left, right


def bounds(visible):
    return time_bounds(np.isfinite(visible[:, :, 12]))


def _joint_anchors(x):
    visible = np.isfinite(x)
    joint = visible & visible[:, :, 12:13]
    left, right = time_bounds(joint)
    lo = np.where(left < 0, right, left).clip(0, 30)
    hi = np.where(right > 30, left, right).clip(0, 30)
    return visible, joint, left, right, lo, hi


def fields(x):
    v, anchors, left, right, a, b = _joint_anchors(x)
    d = np.arange(31)[None, :, None]
    y = np.nan_to_num(x)
    low = np.take_along_axis(y, a, axis=1)
    high = np.take_along_axis(y, b, axis=1)
    background = low + (high - low) * (d - a) / np.maximum(1, b - a)
    lin = background[:, :, 12]
    good = v & (anchors.sum(1, keepdims=True) >= 2) & ~v[:, :, 12:13]
    count = good.sum(2)
    anomaly = np.where(good, x - background, 0).sum(2) / np.maximum(count, 1)
    l, r = left[:, :, 12], right[:, :, 12]
    day = d[:, :, 0]
    gap = np.maximum(0, r - l - 1)
    before, after = time_bounds(count > 0)
    dl = np.where(before > l, day - before, 99)
    dr = np.where(after < r, after - day, 99)
    distance = np.minimum(dl, dr)
    yl = np.take_along_axis(anomaly, before.clip(0, 30), axis=1)
    yr = np.take_along_axis(anomaly, after.clip(0, 30), axis=1)
    z = np.where(dl < dr, yl, np.where(dr < dl, yr, (yl + yr) * 0.5))
    seen = v.sum(2) - v[:, :, 12]
    change = np.where((seen == 0) & (distance < 99), z * np.exp(-distance / 2), anomaly)
    dl = np.where(l >= 0, day - l, 31)
    dr = np.where(r < 31, r - day, 31)
    extra = np.stack(
        [
            change / 0.05,
            anomaly / 0.05,
            count / 24,
            seen / 24,
            dl / 31,
            dr / 31,
            (l < 0) * 1.0,
            (r > 30) * 1.0,
            np.minimum(distance, 31) / 31,
        ],
        axis=2,
    )
    return np.stack([lin, lin + anomaly, lin + change, gap], axis=2).astype("f"), extra.astype("f")


def features(x):
    return tuple(
        np.concatenate(y) for y in zip(*(fields(x[i : i + 384]) for i in range(0, len(x), 384)))
    )


def encode(x):
    """[batch,31,25] -> 18 context features, 5 corrections, 1 linear estimate.
    The last six columns are physical VSM quantities used by frozen MLPs.
    """
    raw, extra = features(x)
    v, anchor, l, r, lo, hi = _joint_anchors(x)
    clock = np.arange(31)[None, :, None]
    y = np.nan_to_num(x)
    a = np.take_along_axis(y, lo, 1)
    b = np.take_along_axis(y, hi, 1)
    n = anchor.sum(1, keepdims=True)
    good = v & (n >= 2) & ~v[:, :, 12:13]
    dev = (y - a - (b - a) * (clock - lo) / np.maximum(1, hi - lo)) * good
    # Differences are evaluated only on jointly observed dates.
    delta = y - y[:, :, 12:13]
    offset = (delta * anchor).sum(1, keepdims=True) / n.clip(1)
    spread = np.sqrt((((delta - offset) * anchor) ** 2).sum(1, keepdims=True) / n.clip(1))
    pos = np.arange(25)
    dist = np.hypot(pos // 5 - 2, pos % 5 - 2)
    w = good * np.exp(-1.3 * dist) / (spread + 0.015) * n / (n + 3)
    den = w.sum(2).clip(1e-8)
    local = (dev * w).sum(2) / den
    spatial = ((y - offset) * w).sum(2) / den
    lin = raw[:, :, 0]
    avail = good.any(2)
    alt = (spatial - lin) * avail
    t = clock[:, :, 0]
    left, right = time_bounds(avail)
    dl = np.where(left > l[:, :, 12], t - left, 99)
    dr = np.where(right < r[:, :, 12], right - t, 99)
    # Interpolate the changes between the last and next supported dates,
    # tapering towards zero at an observed center.
    dl0, dr0 = extra[:, :, 4] * 31, extra[:, :, 5] * 31
    u = np.where(dl < 99, dl, dl0)
    h = np.where(dr < 99, dr, dr0)

    def bridge(e):
        prev = np.take_along_axis(e, left.clip(0, 30), 1) * (dl < 99)
        nxt = np.take_along_axis(e, right.clip(0, 30), 1) * (dr < 99)
        return np.where(avail, e, (prev * h + nxt * u) / np.maximum(1, h + u))

    change = raw[:, :, 2] - lin
    direct = bridge(local)
    neighbor = bridge(alt)
    contrast = b[:, :, 12] - a[:, :, 12]
    med = np.nanmedian(np.where(v[:, :, 12], x[:, :, 12], np.nan), axis=1)
    maxgap = raw[:, :, 3]
    # All residual candidates are expressed relative to the uncorrected center.
    candidates = np.stack([change, direct, neighbor, contrast, med[:, None] - lin], 2)
    context = np.concatenate(
        [
            extra,
            np.stack(
                [
                    lin / 0.3,
                    maxgap / 31,
                    np.minimum(dl, 31) / 31,
                    np.minimum(dr, 31) / 31,
                    direct / 0.05,
                    neighbor / 0.05,
                    contrast / 0.1,
                    (med[:, None] - lin) / 0.1,
                    abs(direct - neighbor) / 0.05,
                ],
                2,
            ),
        ],
        2,
    )
    return np.concatenate([context.clip(-5, 5), candidates, lin[:, :, None]], 2).astype("f")
