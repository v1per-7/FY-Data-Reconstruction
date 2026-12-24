"""Natural missingness demonstration with the frozen B2 checkpoints (no fitting)."""

import json
from datetime import date

import numpy as np

from fy3c.features import time_bounds
from fy3c.inference import MLP_DIR, forecast, load_blends, stored
from fy3c.io import csvout, js
from fy3c.metrics import LONG_GAP_DAYS
from fy3c.observations import composite
from fy3c.paths import DAILY, ROOT, A, B
from fy3c.runtime import B2_MEMORY_FRACTION, SEEDS, configure_device
from fy3c.sampling import MIN_VISIBLE
from fy3c.windows import CORE, view


def run():
    from fy3c.calendar import archive, dates, read_calendar

    _, avail = read_calendar()
    configure_device(B2_MEMORY_FRACTION)
    D1 = DAILY / "details"
    D1.mkdir(parents=True, exist_ok=True)
    day = dates.index(date(2019, 7, 15))
    target = np.arange(13, 18)
    core = slice(day - 15, day + 16)
    dt = [dates[day - 15 + j].isoformat() for j in target]
    config = json.loads((B / "frozen.json").read_text())
    tag = config["winner"]["tag"]
    assert tag == "IF_2_5_31"
    nets = [stored(tag, s) for s in SEEDS]
    mlps = load_blends()
    # Verify against the exact held-area outputs from the previous experiment.
    _, masked, _, _ = view(2019)
    small, _ = forecast(nets, mlps, masked[:96, CORE])
    with np.load(B / "held_predictions.npz") as h:
        sample = h["window"] < 96
        err = np.abs(small[h["window"][sample], h["day"][sample]] - h["selected"][sample])
        assert np.max(err) < 2e-6
        print("replication", len(err), np.max(err), flush=True)
    del masked
    assert avail[core].all()
    raw = archive()[core]
    with np.load(A / "land.npz") as f:
        d = f["domain"]
        w = f["fraction"] * f["area"]
    valid = (raw >= 0).any(-1)
    cnt = valid.sum(0)
    obs = composite(raw[target])
    obs[:, ~d] = np.nan
    empty = ~np.isfinite(obs) & d
    lo, hi = time_bounds(valid, axis=0, select=target)
    gaps = np.maximum(0, hi - lo - 1).astype("u1")
    gaps[:, ~d] = 0
    support = (cnt >= MIN_VISIBLE) & d
    support[:2] = support[-2:] = False
    support[:, :2] = support[:, -2:] = False
    rows, cols = np.where(empty.any(0) & support)
    print("candidate centers", len(rows), flush=True)
    dr, dc = np.indices((5, 5)).reshape(2, -1) - 2
    pred = np.full_like(obs, np.nan)
    base = pred.copy()
    for i in range(0, len(rows), 96):
        r, c = rows[i : i + 96], cols[i : i + 96]
        x = raw[:, r[:, None] + dr, c[:, None] + dc].transpose(1, 0, 2, 3)
        a, b = forecast(nets, mlps, x)
        pred[:, r, c] = a[:, target].T
        base[:, r, c] = b[:, target].T
        if i % (96 * 250) == 0:
            print("inferred", i + len(r), flush=True)
    eligible = empty & support
    assert np.isfinite(pred[eligible]).all()
    ok = eligible & (pred >= 0) & (pred <= 1)
    flag = np.zeros_like(obs, dtype="u1")
    flag[np.isfinite(obs)] = 1
    flag[empty] = 4
    flag[ok & (lo >= 0) & (hi < 31)] = 2
    flag[ok & ((lo < 0) | (hi == 31))] = 3
    flag[eligible & ~ok] = 5
    base[~eligible] = np.nan
    pred[~eligible] = np.nan
    full = np.where(ok, pred, obs)
    assert np.all(np.isfinite(full) == np.isin(flag, [1, 2, 3]))
    assert np.array_equal(full[flag == 1], obs[flag == 1])
    assert np.all((flag > 0) == d)
    np.savez_compressed(
        D1 / "daily.npz",
        obs=obs,
        raw_prediction=pred,
        MLP=base,
        full=full,
        flag=flag,
        gaps=gaps,
        count=cnt.astype("u1"),
        date=dt,
    )
    records = []
    for j, k in enumerate(dt):
        rec = dict(
            date=k,
            study=d.sum(),
            observed=(flag[j] == 1).sum(),
            added=ok[j].sum(),
            two_sides=(flag[j] == 2).sum(),
            one_side=(flag[j] == 3).sum(),
            long_added=(ok[j] & (gaps[j] >= LONG_GAP_DAYS)).sum(),
            unsupported=(flag[j] == 4).sum(),
            out_of_range=(flag[j] == 5).sum(),
            original_share=np.isfinite(obs[j, d]).mean(),
            final_share=np.isfinite(full[j, d]).mean(),
            area_before=w[flag[j] == 1].sum() / w[d].sum(),
            area_after=w[np.isfinite(full[j])].sum() / w[d].sum(),
        )
        assert rec["observed"] + rec["added"] + rec["unsupported"] + rec["out_of_range"] == d.sum()
        records.append(rec)
        print(k, rec["added"], rec["final_share"], rec["out_of_range"])
    csvout(D1 / "coverage.csv", records)
    js(
        D1 / "inference.json",
        dict(
            tag=tag,
            seeds=SEEDS,
            first=str(dates[day - 15]),
            last=str(dates[day + 15]),
            days=dt,
            status="complete",
            minimum=MIN_VISIBLE,
            replication_n=len(err),
            replication_max=float(np.max(err)),
            checkpoint_folder=str(B.relative_to(ROOT)),
            mlp_folder=str(MLP_DIR.relative_to(ROOT)),
        ),
    )


if __name__ == "__main__":
    run()
