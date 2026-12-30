"""Draw fresh two-orbit panels without requiring any visible center after masking."""

import numpy as np

from .calendar import archive, months, read_calendar, years
from .io import csvout, js
from .observations import composite
from .paths import PROTOCOL, SCALE_RUN, B
from .sampling import area, balanced, region
from .support_data import SEED, D, domain


def splits():
    train, held = area()
    mask = domain()
    train &= mask
    held &= mask
    fresh = held.copy()
    # Reserve additional unused centers with a four-cell exclusion halo for future work.
    with (
        np.load(PROTOCOL) as ref,
        np.load(B / "2019.npz") as old,
        np.load(SCALE_RUN / "details/sample2018.npz") as prev,
    ):
        coords = np.concatenate(
            [ref["coords"], old["pool"][:, :2], prev["meta"][:, :2], prev["donor"][:, :2]]
        ).astype(int)
    for r, c in coords:
        fresh[max(0, r - 4) : r + 5, max(0, c - 4) : c + 5] = False
    for r, c in zip(*np.where(fresh)):
        held[r - 4 : r + 5, c - 4 : c + 5] = False
    held[tuple(coords.T)] = False
    assert not (train & held).any()
    np.savez_compressed(D / "splits.npz", train=train, held=held, reserved=fresh)
    print("splits", train.sum(), held.sum(), fresh.sum())
    return train, held


def draw(year, n, allowed, donor=False):
    _, avail = read_calendar()
    rng = np.random.default_rng(SEED + year)
    valid = np.flatnonzero((years == year) & avail)
    t = np.array(
        [j for j in valid if valid[0] + 45 <= j <= valid[-1] - 45 and avail[j - 45 : j + 46].all()]
    )
    t = np.sort(rng.choice(t, min(len(t), 72), replace=False))
    # Find central observations from the compact orbit cache, no completeness filter.
    code = np.load(D / "support.npy", mmap_mode="r")
    rows, cols = np.where(domain())
    ids = np.flatnonzero(allowed[rows, cols])
    options = []
    for j in t:
        k = ids if donor else ids[(code[j, ids] & 3) > 0]
        if not len(k):
            continue
        k = rng.choice(k, min(len(k), 2400), replace=False)
        count = ((code[j - 15 : j + 16, k] & 3) > 0).sum(0)
        options.append(
            np.column_stack((rows[k], cols[k], np.full(len(k), j), count, region(rows[k], cols[k])))
        )
    m = np.concatenate(options)
    key = ((months[m[:, 2]] - 1) // 3 * 24 + m[:, 4]) * 4 + np.digitize(m[:, 3], [6, 13, 22])
    m = m[balanced(key, rng)[:n]]
    assert len(m) == len(np.unique(m[:, :3], axis=0)) == n
    # Gather once per date to avoid repeated paged reads of raw.npy.
    raw = archive()
    x = np.empty((n, 91, 25, 2), "i2")
    dr, dc = np.indices((5, 5)).reshape(2, -1) - 2
    for day in np.unique(m[:, 2, None] + np.arange(-45, 46)):
        j = np.where(abs(m[:, 2] - day) <= 45)[0]
        x[j, day - m[j, 2] + 45] = raw[day, m[j, 0, None] + dr, m[j, 1, None] + dc]
    if not donor:
        assert (x[:, 45, 12] >= 0).any(1).all()
    assert allowed[m[:, 0], m[:, 1]].all()
    if donor:
        return x >= 0, m
    np.savez(D / f"raw{year}.npz", raw=x, meta=m)
    print(year, n, len(t), np.bincount(np.digitize(m[:, 3], [6, 13, 22])), flush=True)


def mixed(year):
    with np.load(D / f"raw{year}.npz") as f:
        x = f["raw"]
        meta = f["meta"]
    n = len(x)
    rng = np.random.default_rng(SEED + year * 2)
    # 40% real donor masks, 10% shorter gaps, 50% 30/45/60-day challenges.
    length = rng.permutation(
        np.resize([0, 0, 0, 0, 0, 0, 0, 0, 7, 14, 30, 30, 30, 30, 45, 45, 45, 60, 60, 60], n)
    )
    kind = rng.integers(1, 4, n)
    kind[length == 0] = 0
    target = np.zeros((n, 31), bool)
    donors = np.full(n, -1)
    with np.load(D / "splits.npz") as sp:
        vis, pool = draw(year, n, sp["held" if year == 2019 else "train"], donor=True)
    np.savez_compressed(
        D / f"donor{year}.npz", pool=pool, bits=np.packbits(vis.reshape(n, -1), axis=1)
    )
    truth = composite(x[:, 30:61, 12])
    for _ in range(80):
        i = np.where((kind == 0) & (donors < 0))[0]
        if not len(i):
            break
        b = rng.integers(n, size=len(i))
        hidden = np.isfinite(truth[i]) & ~vis[b, 30:61, 12].any(-1)
        ok = (
            hidden.any(1) & (meta[i, 2] != pool[b, 2]) & (abs(meta[i, :2] - pool[b, :2]).max(1) > 4)
        )
        target[i[ok]] = hidden[ok]
        donors[i[ok]] = b[ok]
    i = np.where(kind == 0)[0]
    assert (donors[i] >= 0).all()
    x[i] = np.where(vis[donors[i]], x[i], -1)
    # Include mid-gap and near-boundary positions. All segments contain the target day.
    start = np.maximum(0, 45 - (rng.random(n) * length).astype(int))
    start = np.minimum(start, 91 - length)
    start[i] = -1
    for j in np.where(kind > 0)[0]:
        a = start[j]
        b = a + length[j]
        target[j, max(0, a - 30) : min(31, b - 30)] = True
        if kind[j] == 1:
            x[j, a:b, 12] = -1
        if kind[j] == 2:
            x[j, a:b, [6, 7, 8, 11, 12, 13, 16, 17, 18]] = -1
        if kind[j] == 3:
            x[j, a:b] = -1
    target &= np.isfinite(truth)
    assert target.any(1).all() and not (x[:, 30:61, 12][target] >= 0).any()
    np.savez(
        D / f"mix{year}.npz",
        raw=x,
        meta=meta,
        truth=truth,
        score=target,
        kind=kind,
        length=length,
        start=start,
        donors=donors,
    )
    rows = []
    for mode in range(4):
        for size in np.unique(length[kind == mode]):
            j = (kind == mode) & (length == size)
            center = (x[j, :, 12] >= 0).any(2)
            rows.append(
                dict(
                    year=year,
                    mask=mode,
                    days=size,
                    n=j.sum(),
                    labels=target[j].sum(),
                    zero31=(~center[:, 30:61].any(1)).sum(),
                    zero91=(~center.any(1)).sum(),
                    low_before=(meta[j, 3] < 6).sum(),
                )
            )
    return rows


def main():
    train, held = splits()
    rows = []
    for year in [2018, 2014, 2015, 2016, 2017, 2019]:
        if not (D / f"raw{year}.npz").exists():
            draw(year, 4000 if year >= 2018 else 5000, held if year == 2019 else train)
        rows += mixed(year)
        csvout(D / "samples.csv", rows)
    js(
        D / "sampling.json",
        dict(
            seed=SEED,
            train=[2014, 2015, 2016, 2017],
            dev=2018,
            held=2019,
            mask=["transplant", "center", "3x3", "5x5"],
            days=91,
            core=31,
            flags="both orbits hidden, originally valid labels only",
            complete_files=True,
        ),
    )


if __name__ == "__main__":
    main()
