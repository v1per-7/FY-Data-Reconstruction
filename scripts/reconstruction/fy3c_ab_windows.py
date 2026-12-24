import numpy as np

from fy3c.calendar import archive, months, read_calendar, years
from fy3c.io import js
from fy3c.paths import B
from fy3c.sampling import MIN_VISIBLE, area, balanced, draw_donors, region
from fy3c.windows import view

SEED = 20261215


def draw(obs, m, rng):
    return draw_donors(obs, m, rng, attempts=180)


def make(year, n, allowed):
    rng = np.random.default_rng(SEED + year)
    file = archive()
    _, avail = read_calendar()
    valid = np.flatnonzero((years == year) & avail)
    times = np.array(
        [
            t
            for t in valid
            if t - 45 >= valid[0]
            and t + 45 <= valid[-1]
            and avail[t - 15 : t + 16].all()
            and avail[t - 45 : t + 46].sum() >= 86
        ]
    )
    print(year, len(times))
    chosen = np.sort(rng.choice(times, min(48, len(times)), replace=False))
    rr, cc = np.where(allowed)
    group = region(rr, cc)
    candidates = []
    for t in chosen:
        k = rng.choice(len(rr), min(5500, len(rr)), replace=False)
        r, c = rr[k], cc[k]
        count = (file[t - 15 : t + 16, r, c] >= 0).any(-1).sum(0)
        ok = count >= MIN_VISIBLE + 1
        ids = np.flatnonzero(ok)
        key = group[k[ids]] * 3 + np.digitize(count[ids], [13, 22])
        take = ids[balanced(key, rng)[: max(450, 3 * n // len(chosen))]]
        candidates.append(
            np.column_stack((r[take], c[take], np.full(len(take), t), count[take], group[k[take]]))
        )
    m = np.concatenate(candidates)
    obs = np.empty((len(m), 31, 2), bool)
    for t in chosen:
        k = np.flatnonzero(m[:, 2] == t)
        r, c = m[k, :2].T
        obs[k] = (file[t - 15 : t + 16, r, c] >= 0).transpose(1, 0, 2)
    donors = np.stack([draw(obs, m, rng) for _ in range(4 if year < 2018 else 1)], 1)
    good = np.flatnonzero((donors >= 0).all(1))
    key = ((months[m[good, 2]] - 1) // 3 * 24 + m[good, 4]) * 3 + np.digitize(m[good, 3], [13, 22])
    target = good[balanced(key, rng)[:n]]
    assert len(target) == n, (len(target), year)
    donor = donors[target]
    ids, inv = np.unique(np.c_[target, donor].ravel(), return_inverse=True)
    windows = np.empty((len(ids), 91, 25, 2), "i2")
    dr, dc = np.indices((5, 5)).reshape(2, -1) - 2
    for t in chosen:
        k = np.flatnonzero(m[ids, 2] == t)
        r, c = m[ids[k], :2].T
        windows[k] = file[t - 45 : t + 46, r[:, None] + dr, c[:, None] + dc].transpose(1, 0, 2, 3)
    loc = inv.reshape(n, -1)
    assert allowed[m[ids, 0], m[ids, 1]].all()
    np.savez_compressed(
        B / f"{year}.npz",
        raw=windows[loc[:, 0]],
        valid=np.packbits((windows >= 0).reshape(len(ids), -1), axis=1),
        donor=loc[:, 1:],
        meta=m[target],
        pool=m[ids],
    )
    print("ready", year, n, len(set(m[target, 2])), flush=True)


if __name__ == "__main__":
    B.mkdir(parents=True, exist_ok=True)
    train, held = area()
    for y in range(2014, 2020):
        if not (B / f"checked{y}.json").exists():
            make(y, 5000 if y < 2018 else 1800 if y == 2018 else 4000, train if y != 2019 else held)
        for k in range(4 if y < 2018 else 1):
            view(y, k)
        js(B / f"checked{y}.json", dict(checked=True))
