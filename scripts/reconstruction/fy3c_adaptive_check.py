"""Independent protocol checks. Row alignment, paired errors, and conditional weights."""

import numpy as np
from fy3c.adaptive import DETAIL as D
from fy3c.adaptive import backbones, encode_all
from fy3c.features import time_bounds
from fy3c.io import csvout, js
from fy3c.metrics import interval
from fy3c.runtime import B2_MEMORY_FRACTION, configure_device
from fy3c.support_data import D as OLD
from fy3c_adaptive_score import forecast, restore
from fy3c_adaptive_train import MODES, load


def main():
    configure_device(B2_MEMORY_FRACTION)
    nets = backbones()
    dev = load("2018")
    with np.load(OLD / "2018_data.npz") as f:
        x = f["x"][:64]
        score = f["score"][:64]
    target = x[:, 30:61, 12]
    assert (target[score] < 0).all()
    # Reconstruct mask after changing all hidden labels; no effect on any feature.
    target[score] = 999
    x[:, 30:61, 12][score] = -1
    z = encode_all(x, nets)
    np.testing.assert_allclose(z, dev["z"][:64], atol=1e-6)
    x[:, :15] = -1
    x[:, 76:] = -1
    altered = encode_all(x, nets)
    np.testing.assert_allclose(z[:, :, :2], altered[:, :, :2], atol=1e-6)
    x[:, :30] = -1
    x[:, 61:] = -1
    np.testing.assert_allclose(z[:, :, 0], encode_all(x, nets)[:, :, 0], atol=1e-6)
    d = load("2019")
    with np.load(OLD / "mix2019.npz") as f:
        mask = f["score"]
        assert np.array_equal(f["meta"], d["meta"])
        assert np.array_equal(mask, d["score"])
        assert np.array_equal(f["truth"][mask], d["truth"][mask])
        raw = f["raw"]
        assert (raw[:, 30:61, 12][mask] < 0).all()
    valid = (raw[:, :, 12] >= 0).any(-1)
    left, right = time_bounds(valid)
    i, t = np.where(mask & (d["n91"] > 0)[:, None])
    j = t + 30
    length = d["length"][i]
    y = d["truth"][i, t]
    m = d["meta"][i]
    assert len(np.unique(m[:, 0] // 30 * 50 + m[:, 1] // 30)) == 60
    long = length >= 30
    with np.load(D / "held_predictions.npz") as f:
        p = dict(f)
    for mode in MODES:
        np.testing.assert_allclose(
            p[mode][i, t],
            np.mean([p[f"{mode}_{seed}"][i, t] for seed in range(20261026, 20261029)], axis=0),
        )
        for seed in range(20261026, 20261029):
            net = restore(mode, seed)
            v = forecast(d["z"][:256], net)[0]
            take = d["n91"][:256] > 0
            np.testing.assert_allclose(v[take], p[f"{mode}_{seed}"][:256][take], atol=1e-6)
    rows = []
    for key, q in dict(
        long=long,
        short=(length == 0) & (d["gap"][i, t] < 7),
        one_side=long & ((left[i, j] < 0) | (right[i, j] >= 91)),
        two_side=long & (left[i, j] >= 0) & (right[i, j] < 91),
        all_scales=long & (d["n31"][i] > 0),
        only91=long & (~valid[i, 15:76].any(1)),
        donor_long=(length == 0) & (d["gap"][i, t] >= 30),
    ).items():
        w = p["learn_alpha"][i[q], t[q]]
        row = dict(group=key, n=q.sum(), **{f"w{h}": v for h, v in zip([31, 61, 91], w.mean(0))})
        for tag in ["linear", "same", "mix", "fixed", "learn", "rule"]:
            e = p[tag][i[q], t[q]] - y[q]
            row[tag] = abs(e).mean()
            row[tag + "_bias"] = e.mean()
        rows.append(row)
    csvout(D / "sides.csv", rows)
    # Variation and peak timing on a common set, matching the previous study.
    rows = []
    for k in np.unique(i[long]):
        s = mask[k]
        a = d["truth"][k, s]
        if len(a) < 5 or np.ptp(a) < 0.005:
            continue
        row = dict(window=k, block=d["meta"][k, 0] // 30 * 50 + d["meta"][k, 1] // 30)
        for tag in ["linear", "same", "mix", "fixed", "learn", "rule"]:
            b = p[tag][k, s]
            row[tag] = np.mean(abs((a - a.mean()) - (b - b.mean())))
            row[tag + "_span"] = abs(np.ptp(a) - np.ptp(b))
            if 0 < a.argmax() < len(a) - 1 and np.ptp(b) > 1.0e-6:
                days = np.flatnonzero(s)
                row[tag + "_peak"] = abs(days[b.argmax()] - days[a.argmax()])
        rows.append(row)
    assert len(rows) == 1595
    shared = [r for r in rows if len(r) == 20]
    csvout(D / "events.csv", rows)
    metrics = {
        k: np.mean([r[k] for r in shared if k in r])
        if k.endswith("_peak")
        else np.mean([r[k] for r in rows])
        for k in shared[0]
        if k not in ["window", "block"]
    }
    delta = np.array([r["fixed"] - r["same"] for r in rows])
    lo, hi = interval(delta, np.array([r["block"] for r in rows]))
    print(metrics, lo, hi)
    js(
        D / "checks.json",
        dict(verified=True, events=len(rows), peaks=len(shared), lo=lo, hi=hi, metrics=metrics),
    )


if __name__ == "__main__":
    main()
