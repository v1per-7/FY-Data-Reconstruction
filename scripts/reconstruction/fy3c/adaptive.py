"""Stage 3. Multiscale inputs calculated only from the already masked FY window."""

import numpy as np
import torch

from .features import time_bounds
from .inference import stored
from .observations import composite
from .paths import EXPERIMENTS
from .runtime import DEVICE, SEEDS, guard

OUT = EXPERIMENTS / "fy3c_adaptive_v1"
DETAIL = OUT / "details"
SCALES = (31, 61, 91)
# 0 valid, 1 bracket, 2 calibrated, 3 raw neighbor coverage
# All candidate values are in physical units.
CANDIDATES = ("linear", "same", "local", "offset", "bridge", "median", "borrow", "closest")
EXTRAS = ("if_delta", "slope", "season", "local_delta", "offset_delta")
N_VALUE = len(CANDIDATES) + len(EXTRAS)


def prior_features(x):
    """For each day, interpolate paired center and neighbor levels at shared dates."""
    n = x.shape[1]
    valid = np.isfinite(x)
    v = valid[:, :, 12]
    y = np.nan_to_num(x)
    pair = valid & v[:, :, None]
    t = np.arange(n)[None, :, None]
    l, r = time_bounds(pair)
    a = np.where(l < 0, r, l).clip(0, n - 1)
    b = np.where(r == n, l, r).clip(0, n - 1)
    get = lambda data, idx: np.take_along_axis(data, idx, 1)
    lo, hi = get(y, a), get(y, b)
    w = (t - a) / np.maximum(1, b - a)
    bg = lo + (hi - lo) * w
    lin = bg[:, :, 12]
    count = pair.sum(1, keepdims=True)
    delta = y - y[:, :, 12:13]
    bias = (delta * pair).sum(1, keepdims=True) / count.clip(1)
    sd = np.sqrt((((delta - bias) * pair) ** 2).sum(1, keepdims=True) / count.clip(1))
    good = valid & (count >= 2)
    good[:, :, 12] = False
    num = good.sum(2)
    pos = np.arange(25)
    dist = np.hypot(pos // 5 - 2, pos % 5 - 2)
    weight = good * np.exp(-1.3 * dist) / (sd + 0.015) * count / (count + 3)
    weight /= weight.sum(2, keepdims=True).clip(1e-10)
    avg = lambda u: (weight * u).sum(2)
    anomaly = y - bg
    same = lin + (anomaly * good).sum(2) / num.clip(1)
    local = lin + avg(anomaly)
    offset = lin + avg(y - bias - lin[:, :, None])
    # Correct the neighbor by the interpolated difference at common dates.
    d1, d2 = get(delta, a), get(delta, b)
    adjusted = y - (d1 + (d2 - d1) * w)
    closest = lin + avg(adjusted - lin[:, :, None])
    have = num > 0
    ordered = np.sort(np.where(good, adjusted, 2.0), axis=2)
    take = lambda idx: np.take_along_axis(ordered, idx[:, :, None], axis=2)[:, :, 0]
    median = np.where(have, 0.5 * (take(num // 2) + take(((num - 1) // 2).clip(0))), lin)
    day = t[:, :, 0]
    left, right = l[:, :, 12], r[:, :, 12]
    u, h = time_bounds(have)
    before = u > left
    after = h < right
    dl = np.where(before, day - u, np.where(left >= 0, day - left, n))
    dr = np.where(after, h - day, np.where(right < n, right - day, n))
    diff = closest - lin
    prior = get(diff, u.clip(0, n - 1)) * before
    nxt = get(diff, h.clip(0, n - 1)) * after
    bridge = np.where(have, closest, lin + (prior * dr + nxt * dl) / np.maximum(1, dl + dr))
    cnt = v.sum(1, keepdims=True)
    visible = np.broadcast_to(cnt > 0, lin.shape)
    both = (left >= 0) & (right < n)
    slope = hi[:, :, 12] - lo[:, :, 12]
    center_mean = y[:, :, 12].sum(1, keepdims=True) / cnt.clip(1)
    spread = np.sqrt(avg((adjusted - closest[:, :, None]) ** 2))
    separation = np.minimum(np.where(before, dl, 91), np.where(after, dr, 91))
    stats = [
        visible,
        both,
        num / 24,
        (valid.sum(2) - v) / 24,
        (day - left).clip(0, 91) / 31,
        (right - day).clip(0, 91) / 31,
        left < 0,
        right >= n,
        np.broadcast_to(cnt / n, lin.shape),
        np.full_like(lin, n / 91),
        avg(count) / n,
        avg(sd) / 0.05,
        avg(abs(bias)) / 0.05,
        avg(dist) / 3,
        spread / 0.05,
        avg((l >= 0) & (r < n)),
        separation / 10,
        lin / 0.3,
        slope / 0.1,
        (center_mean - lin) / 0.08,
        (same - lin) / 0.05,
        (closest - lin) / 0.05,
        (offset - lin) / 0.05,
        (bridge - lin) / 0.05,
        (median - closest) / 0.03,
        (offset - closest) / 0.03,
        (local - closest) / 0.03,
        abs(closest - same) / 0.03,
        avg(abs(y - bias - offset[:, :, None])) / 0.04,
        np.minimum(day - left, right - day) / 15,
    ]
    candidates = [lin, same, local, offset, bridge, median, closest]
    start = (n - 31) // 2
    core = slice(start, start + 31)
    context = np.stack(stats, -1)[:, core].clip(-5, 5)
    values = np.stack(candidates + [slope, center_mean - lin], -1)[:, core]
    return context, values


@torch.inference_mode()
def encode_batch(raw, net):
    """Separate the frozen ImputeFormer residual and the former 10% direct correction."""
    n = net.days
    start = (91 - n) // 2
    z = raw[:, start : start + n]
    context, vals = prior_features(composite(z))
    guard()
    y, v, ok, c, dt = net._observations(torch.as_tensor(raw, device=DEVICE))
    att, gate, borrow = net._neighbors(ok, c)
    q = net._imputeformer_residual(y, v, ok, c, dt, att)
    lo = (n - 31) // 2
    sl = slice(lo, lo + 31)
    q = q[:, sl].cpu().numpy()
    borrow = (borrow[:, sl] * 0.14 + 0.21).cpu().numpy()
    linear, same, local, offset, bridge, median, closest, slope, season = vals.transpose(2, 0, 1)
    borrow = np.where(context[:, :, 2] > 0, borrow, linear)
    values = np.stack(
        [
            linear,
            same,
            local,
            offset,
            bridge,
            median,
            borrow,
            closest,
            q,
            slope,
            season,
            local - linear,
            offset - linear,
        ],
        -1,
    )
    result = np.concatenate(
        [
            context,
            (q / 0.02)[:, :, None].clip(-5, 5),
            ((borrow - closest) / 0.05)[:, :, None].clip(-5, 5),
            values,
        ],
        -1,
    ).astype("f")
    assert np.isfinite(result).all()
    result[context[:, :, 0] == 0] = 0
    return result


def encode_all(x, models):
    return np.stack(
        [
            np.concatenate([encode_batch(x[i : i + 64], net) for i in range(0, len(x), 64)])
            for net in models
        ],
        axis=2,
    )


def backbones():
    return [stored(f"IF_2_5_{n}", SEEDS[0]) for n in SCALES]
