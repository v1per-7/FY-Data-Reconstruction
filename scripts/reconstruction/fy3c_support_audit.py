"""Reconstruct all target and input masks independently of the sampler."""

import numpy as np
from fy3c.calendar import read_calendar, years
from fy3c.features import features
from fy3c.io import js
from fy3c.metrics import interval
from fy3c.observations import composite
from fy3c.paths import STRATEGY_RUN, B
from fy3c.support_data import D
from fy3c.support_models import bases


def audit():
    with np.load(D / "splits.npz") as h:
        tr, held, reserved = h["train"], h["held"], h["reserved"]
    # No patch overlaps across any training and assessment centers.
    for i in range(-4, 5):
        for j in range(-4, 5):
            assert not (np.roll(tr, (i, j), (0, 1)) & (held | reserved)).any()
            assert not (np.roll(reserved, (i, j), (0, 1)) & held).any()
    _, avail = read_calendar()
    summary = []
    for year in range(2014, 2020):
        if year <= 2017:
            with (
                np.load(B / f"{year}.npz") as h,
                np.load(STRATEGY_RUN / f"details/raw{year}.npz") as f,
            ):
                for coords in (h["pool"], f["meta"], f["donor_meta"]):
                    assert not (held | reserved)[tuple(coords[:, :2].T)].any()
        with (
            np.load(D / f"raw{year}.npz") as h,
            np.load(D / f"donor{year}.npz") as v,
            np.load(D / f"mix{year}.npz") as f,
        ):
            x = h["raw"]
            m = h["meta"]
            pool = v["pool"]
            valid = np.unpackbits(v["bits"], axis=1, count=4550).reshape(x.shape).astype(bool)
            assert np.array_equal(m, f["meta"])
            for q in (m, pool):
                assert (tr if year < 2019 else held)[tuple(q[:, :2].T)].all()
                days = q[:, 2, None] + np.arange(-45, 46)
                assert avail[days].all() and (years[days] == year).all()
            truth = composite(x[:, 30:61, 12])
            np.testing.assert_equal(truth, f["truth"])
            kind, ds, start, length = [f[k] for k in ["kind", "donors", "start", "length"]]
            i = np.flatnonzero(kind == 0)
            assert (ds[i] >= 0).all()
            q = pool[ds[i]]
            assert (q[:, 2] != m[i, 2]).all() and (abs(q[:, :2] - m[i, :2]).max(1) > 4).all()
            mask = np.ones_like(x, dtype=bool)
            mask[i] = valid[ds[i]]
            inside = (np.arange(91) >= start[:, None]) & (np.arange(91) < (start + length)[:, None])
            for side in [1, 2, 3]:
                distance = np.max(abs(np.indices((5, 5)) - 2), axis=0).ravel()
                hide = inside[:, :, None] & (kind[:, None, None] == side) & (distance < side)
                mask[hide] = False
            expected = np.where(mask, x, -1)
            np.testing.assert_array_equal(expected, f["raw"])
            np.testing.assert_array_equal(
                f["score"], np.isfinite(truth) & ~mask[:, 30:61, 12].any(-1)
            )
            assert (f["score"].sum(1) > 0).all()
            # Independently validate the 31d baseline calculation against existing features.
            z = composite(expected[:256, 30:61])
            z = z[np.isfinite(z[:, :, 12]).any(1)]
            lin, same, _ = bases(z)
            np.testing.assert_allclose(
                np.stack((lin, same), 2), features(z)[0][:, :, :2], atol=1e-7
            )
            summary.append(
                dict(
                    year=year,
                    n=len(m),
                    unique_targets=len(np.unique(m[:, :3], axis=0)),
                    dates=len(set(m[:, 2])),
                    blocks=len(set(m[:, 0] // 30 * 50 + m[:, 1] // 30)),
                    scored=int(f["score"].sum()),
                    center_any91=int((expected[:, :, 12] >= 0).any((1, 2)).sum()),
                )
            )
    js(
        D / "audit.json",
        dict(annual=summary, reserve_centers=reserved.sum(), leakage_checks="pass"),
    )
    print(summary)
    with np.load(D / "cliff.npz") as h:
        y = h["truth"]
        all6 = np.logical_and.reduce(
            [np.isfinite(h[k][:5, 5]) for k in ["linear91", "same91", "CNN", "CR", "IF91", "T1"]]
        ).all(0)
        print("common", all6.sum())
        for k in ["same91", "IF91", "T1", "CNN", "CR", "linear91"]:
            print(k, abs(h[k][:5, 5, all6] - y[all6]).mean(1))
        for day in [3, 4, 6]:
            e = abs(h["same91"][day] - y)
            for a, b in [(1, 0), (2, 1), (4, 2)]:
                d = e[a] - e[b]
                print(day, a, b, d.mean(), interval(d, h["block"]))
    with np.load(D / "natural.npz") as f:
        s = f["counts"]
        print("missing without neighbor", s[2:, 0].sum(), s[4:, 0].sum())


if __name__ == "__main__":
    audit()
