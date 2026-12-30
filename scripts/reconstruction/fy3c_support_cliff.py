"""Same target/day panel for time, spatial and time-by-space stress tests."""

import numpy as np
from fy3c.io import csvout, js
from fy3c.metrics import interval
from fy3c.runtime import B2_MEMORY_FRACTION, configure_device
from fy3c.support_data import SEED, D
from fy3c.support_models import Frozen, composite

LENGTHS = [3, 7, 14, 21, 30, 45, 60]
NEIGHBORS = [0, 2, 6, 12, 18]


def panel():
    with np.load(D / "raw2018.npz") as f:
        x, m = f["raw"], f["meta"]
    v = (x >= 0).any(-1)
    rem = v.copy()
    rem[:, 15:75, 12] = False
    eligible = v[:, 45] & ((rem & rem[:, :, 12:13]).sum(1) >= 2)
    eligible[:, 12] = False
    sel = (eligible.sum(1) >= 18) & v[:, :15, 12].any(1) & v[:, 75:, 12].any(1)
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(np.flatnonzero(sel))[:800]
    assert len(ids) > 200
    rank = np.argsort(
        np.argsort(rng.random(eligible[ids].shape) + 2 * (~eligible[ids]), axis=1), axis=1
    )
    return x[ids], m[ids], rank


def main():
    configure_device(B2_MEMORY_FRACTION)
    net = Frozen()
    x, m, rank = panel()
    y = composite(x[:, 45, 12])
    block = m[:, 0] // 30 * 50 + m[:, 1] // 30
    print("panel", len(y), len(np.unique(block)), flush=True)
    rows = []
    stored = {}
    for days in LENGTHS:
        start = 45 - days // 2
        for n in NEIGHBORS + [-1, -2]:
            # -1: center alone masked. -2: patch missing only on the target date.
            z = x.copy()
            z[:, start : start + days, 12] = -1
            if n >= 0:
                z[:, start : start + days] = np.where(
                    (rank < n)[:, None, :, None], z[:, start : start + days], -1
                )
            elif n == -2:
                z[:, 45] = -1
            assert (z[:, 45, 12] < 0).all()
            p = {key: a[:, 15] for key, a in net.predict(z).items()}
            if n >= 0:
                assert (p["qual91"] == n).all()
            for key, pred in p.items():
                stored.setdefault(key, []).append(pred)
                if key.startswith("qual"):
                    continue
                ok = np.isfinite(pred)
                row = dict(days=days, neighbors=n, method=key, n=int(ok.sum()), total=len(y))
                if ok.any():
                    error = pred[ok] - y[ok]
                    delta = abs(error) - abs(p["linear91"][ok] - y[ok])
                    lo, hi = interval(delta, block[ok])
                    row.update(
                        mae=abs(error).mean(),
                        rmse=np.mean(error**2) ** 0.5,
                        delta=delta.mean(),
                        lo=lo,
                        hi=hi,
                    )
                rows.append(row)
        print(
            days,
            [
                (r["method"], round(r.get("mae", -1), 5))
                for r in rows
                if r["days"] == days and r["neighbors"] == -1
            ],
            flush=True,
        )
        csvout(D / "cliff.csv", rows)
    np.savez_compressed(
        D / "cliff.npz",
        truth=y,
        meta=m,
        block=block,
        rank=rank,
        **{k: np.array(a).reshape(7, 7, -1) for k, a in stored.items()},
    )
    js(
        D / "cliff.json",
        dict(
            n=len(y),
            blocks=len(np.unique(block)),
            seed=SEED,
            length=LENGTHS,
            neighbors=NEIGHBORS + [-1, -2],
            year=2018,
        ),
    )


if __name__ == "__main__":
    main()
