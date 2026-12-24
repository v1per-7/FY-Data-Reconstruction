"""Sample coverage, donor isolation, and an independent one-orbit masking diagnostic."""

import numpy as np

from fy3c.calendar import months
from fy3c.io import csvout
from fy3c.metrics import LONG_GAP_DAYS
from fy3c.paths import B
from fy3c.sampling import area
from fy3c.windows import view


def single(raw, meta):
    # A diagnostic for a different task: predict one orbit on a paired day.
    c = raw[:, 30:61, 12, :].astype(float) * 0.001
    v = c >= 0
    shared = v.all(-1)
    k, t = np.where(shared)
    rows = []
    for j in (0, 1):
        other = 1 - j
        count = shared.sum(1)[k] - 1
        delta = c[..., j] - c[..., other]
        offset = ((shared * delta).sum(1)[k] - delta[k, t]) / np.maximum(1, count)
        a = np.arange(31)
        left = np.where((a < t[:, None]) & v[k, :, j], a, -1).max(1)
        right = np.where((a > t[:, None]) & v[k, :, j], a, 31).min(1)
        use = (count >= 2) & (left >= 0) & (right < 31)
        i, lo, hi, now = map(lambda x: x[use], (k, left, right, t))
        lin = (c[i, lo, j] * (hi - now) + c[i, hi, j] * (now - lo)) / (hi - lo)
        truth = c[i, now, j]
        paired = c[i, now, other]
        rows.append(
            dict(
                target="AD"[j],
                points=len(i),
                paired_available=len(k),
                own_temporal=abs(lin - truth).mean(),
                other_orbit=abs(paired - truth).mean(),
                other_adjusted=abs(paired + offset[use] - truth).mean(),
                pixels=len(np.unique(meta[i, :2], axis=0)),
            )
        )
    csvout(B / "single_orbit.csv", rows)
    print(rows)


def run():
    train, held = area()
    assert not (train & held).any()
    rows = []
    strata = []
    for y in range(2014, 2020):
        with np.load(B / f"{y}.npz") as f:
            meta = f["meta"]
            donor = f["pool"][f["donor"]]
            assert np.all(donor[..., 2] != meta[:, None, 2])
            assert np.all(abs(donor[..., :2] - meta[:, None, :2]).max(2) > 4)
            for view_id in range(donor.shape[1]):
                raw, x, score, meta = view(y, view_id)
                assert np.all(score.sum(1) >= 1)
                visible = (x[:, 30:61, 12] >= 0).any(-1)
                i, t = np.where(score[:, 30:61])
                days = np.arange(31)
                a = np.where(visible[i] & (days < t[:, None]), days, -1).max(1)
                b = np.where(visible[i] & (days > t[:, None]), days, 31).min(1)
                length = b - a - 1
                rec = {
                    "year": y,
                    "mask": view_id,
                    "windows": len(meta),
                    "regions": len(np.unique(meta[:, 4])),
                    "dates": len(np.unique(meta[:, 2])),
                    "pixels": len(np.unique(meta[:, :2], axis=0)),
                    "points": len(t),
                    "unique_target_dates": len(
                        np.unique(np.c_[meta[i, :2], meta[i, 2] + t - 15], axis=0)
                    ),
                    "long": sum(length >= LONG_GAP_DAYS),
                    "verylong": sum(length >= 14),
                    "max": length.max(),
                    "long_twosided": sum((length >= LONG_GAP_DAYS) & (a >= 0) & (b <= 30)),
                }
                rows.append(rec)
                if view_id == 0:
                    if y == 2019:
                        single(raw, meta)
                    q = (months[meta[:, 2]] - 1) // 3 + 1
                    density = np.digitize(meta[:, 3], [13, 22])
                    for t1, t2, t3 in np.unique(np.c_[q, meta[:, 4], density], axis=0):
                        w = (q == t1) & (meta[:, 4] == t2) & (density == t3)
                        strata.append(dict(year=y, quarter=t1, region=t2, density=t3, n=w.sum()))
    csvout(B / "samples.csv", rows)
    csvout(B / "strata.csv", strata)


if __name__ == "__main__":
    run()
