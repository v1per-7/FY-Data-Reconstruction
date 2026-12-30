"""Support experiment: MODIS domain, actual gaps and isolated samples."""

import h5py
import numpy as np

from .calendar import archive, read_calendar
from .io import csvout
from .paths import EXPERIMENTS

OUT = EXPERIMENTS / "fy3c_support_v1"
D = OUT / "details"
SEED = 20261216
nc = EXPERIMENTS / "fy3c_MODIS_20261215/FY3C_MODIS_2014-2019.nc"
bins = [1, 4, 7, 14, 30, 60, 90]
names = ["1-3", "4-6", "7-13", "14-29", "30-59", "60-89", "90+"]


def domain():
    with h5py.File(nc) as f:
        return f["study"][:].astype(bool)


def natural():
    D.mkdir(exist_ok=True, parents=True)
    raw = archive()
    mask = domain()
    _, avail = read_calendar()
    # Store only central cells in the domain. Low 2 bits encode orbit flags.
    path = D / "support.npy"
    data = np.lib.format.open_memmap(path, "w+", dtype="u1", shape=(len(raw), mask.sum()))
    for i, x in enumerate(raw):
        a = x[..., 0] >= 0
        b = x[..., 1] >= 0
        v = a | b
        # 5x5 integral image without wrapping at domain edges.
        c = np.pad(v, ((3, 2), (3, 2))).cumsum(0, dtype="i4").cumsum(1, dtype="i4")
        n = c[5:, 5:] - c[5:, :-5] - c[:-5, 5:] + c[:-5, :-5] - v
        data[i] = ((n.astype("u1") << 2) + a + 2 * b)[mask]
        if i % 400 == 0:
            print("calendar", i, flush=True)
    data.flush()
    counts = np.zeros((7, 25), dtype="i8")
    support = np.zeros((7, 3, 4), dtype="i8")
    orbits = np.zeros((7, 3), dtype="i8")
    layers = np.zeros((4, mask.sum()), dtype="i4")
    cuts = 0
    t = np.arange(len(raw), dtype="i2")[None]
    for st in range(0, mask.sum(), 512):
        sl = slice(st, st + 512)
        z = data[:, sl].T.copy()
        obs = (z & 3) > 0
        miss = ~obs & avail
        l = np.maximum.accumulate(np.where(miss, -1, t), 1)
        r = np.minimum.accumulate(np.where(miss, len(raw), t)[:, ::-1], 1)[:, ::-1]
        good = miss & (l >= 0) & (r < len(raw)) & avail[l] & avail[r.clip(max=len(raw) - 1)]
        cuts += int(miss.sum() - good.sum())
        i, j = np.where(good)
        g = np.searchsorted(bins, r[i, j] - l[i, j] - 1, side="right") - 1
        nei = z[i, j] >> 2
        counts += np.bincount(g * 25 + nei, minlength=175).reshape(7, 25)
        for k, w in enumerate([15, 30, 45]):
            before = j - l[i, j] <= w
            after = r[i, j] - j <= w
            code = before.astype(int) + 2 * after
            support[:, k] += np.bincount(g * 4 + code, minlength=28).reshape(7, 4)
        # 91-day counts restricted to the uninterrupted archive containing the target.
        prev = np.maximum.accumulate(np.where(avail, -1, t), 1)[0]
        nxt = np.minimum.accumulate(np.where(avail, len(raw), t)[:, ::-1], 1)[0, ::-1]
        for k, m in enumerate([(z & 1) > 0, (z & 2) > 0, obs]):
            cum = np.pad(m.cumsum(1, dtype="i2"), ((0, 0), (1, 0)))
            num = cum[i, np.minimum(j + 46, nxt[j])] - cum[i, np.maximum(j - 45, prev[j] + 1)]
            orbits[:, k] += np.bincount(g, weights=num, minlength=7).astype("i8")
        for k, sel in enumerate(
            [g >= 4, (g >= 4) & (code == 0), (g >= 4) & (code == 0) & (nei == 0), g >= 0]
        ):
            layers[k, sl] = np.bincount(i[sel], minlength=len(z))
    print(counts.sum(1), cuts, flush=True)
    assert counts.sum() == 115894668 and cuts == 97139888 and counts[4:].sum() == 34977070
    assert (support.sum(2) == counts.sum(1)[:, None]).all()
    np.savez_compressed(
        D / "natural.npz",
        mask=mask,
        layers=layers,
        counts=counts,
        support=support,
        orbits=orbits,
        cuts=cuts,
    )
    rows = []
    for k, tag in enumerate(names):
        s = counts[k].sum()
        row = dict(days=tag, n=s, no_neighbor=counts[k, 0] / s)
        for w, q in zip([31, 61, 91], support[k]):
            for key, num in zip(["neither", "before", "after", "both"], q):
                row[f"{key}{w}"] = num / s
        for key, num in zip(["A91", "D91", "any91"], orbits[k]):
            row[key] = num / s
        rows.append(row)
    csvout(D / "natural.csv", rows)


if __name__ == "__main__":
    natural()
