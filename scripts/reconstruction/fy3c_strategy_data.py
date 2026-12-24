"""Prepare random calendar starts and natural donor masks for training only."""

from datetime import date, timedelta

import h5py
import numpy as np

from fy3c.observations import orbit_composite
from fy3c.paths import FY_SOURCE as ROOT
from fy3c.sampling import SHAPE, area, balanced, draw_donors, sample
from fy3c.splits import C, D, save

SEED = 20261214


def draw(obs, meta, rng):
    return draw_donors(obs, meta, rng, attempts=160)


def prepare(year, files, train):
    rng = np.random.default_rng(SEED + year)
    # Read each day once. Offsets vary within the available calendar.
    jan = date(year, 1, 1)
    n = (date(year + 1, 1, 1) - jan).days
    starts = np.sort(rng.choice(n - 30, 96, replace=False))
    buf = np.empty((31, *SHAPE), "f")
    annual = []
    for day in range(n):
        path = files.get(jan + timedelta(days=day))
        if path:
            with h5py.File(path) as src:
                buf[day % 31] = orbit_composite(src)
        else:
            buf[day % 31] = np.nan
        start = day - 30
        if start not in starts:
            continue
        w, m = sample(buf, train, 360, rng, start)
        if len(w):
            annual.append((w[:, (start + np.arange(31)) % 31], m))
    x, m = (np.concatenate(t) for t in zip(*annual))
    obs = np.isfinite(x[:, :, 12])
    donors = np.stack([draw(obs, m, rng) for _ in range(12)], 1)
    ok = np.flatnonzero((donors >= 0).all(1))
    q = np.array([((jan + timedelta(days=int(t) + 15)).month - 1) // 3 for t in m[ok, 2]])
    key = (q * 24 + m[ok, 4]) * 3 + np.digitize(m[ok, 3], [13, 22])
    target = ok[balanced(key, rng)[:5000]]
    assert len(target) == 5000
    ds = donors[target]
    assert train[m[:, 0], m[:, 1]].all()
    np.savez_compressed(
        D / f"raw{year}.npz",
        x=x[target],
        meta=m[target],
        donors=ds,
        donor_meta=m,
        valid=np.packbits(np.isfinite(x).reshape(len(x), -1), axis=1),
    )
    print(year, len(target), len(np.unique(m[target, 2])), flush=True)


if __name__ == "__main__":
    for d in (D, C):
        d.mkdir(parents=True, exist_ok=True)
    from prepare_fy3c_benchmark_diagnostics import discover_files

    files = discover_files(ROOT, set(range(2014, 2018)))
    train, _ = area()
    for year in range(2014, 2018):
        if not (D / f"raw{year}.npz").exists():
            prepare(year, files, train)
    save(
        "sampling.json",
        dict(
            seed=SEED,
            annual=5000,
            draws=12,
            days=31,
            stratification="year, midpoint quarter, grid zone and observed center days",
            masks="same year, different start, separated centers, at least 5 remaining observations",
        ),
    )
