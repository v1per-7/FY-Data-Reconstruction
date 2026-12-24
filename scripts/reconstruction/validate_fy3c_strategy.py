"""Frozen paired comparison and export of the three-seed predictor."""

import json

import numpy as np
import torch

from fy3c.inference import reconstruct as reconstruct
from fy3c.inference import restore
from fy3c.metrics import LONG_GAP_DAYS, interval
from fy3c.runtime import STRATEGY_MEMORY_FRACTION, configure_device
from fy3c.sampling import area
from fy3c.splits import OLD, D, save, split
from fy3c.strategy import infer, pack, tensors


def run():
    configure_device(STRATEGY_MEMORY_FRACTION)
    finalists = json.loads((D / "finalists.json").read_text())
    save(
        "freeze.json",
        dict(
            primary="three-seed mean prediction of blend",
            checkpoints=finalists,
            baseline="cross",
            controls=["weighted_bridge", "cnn", "same"],
            bootstrap="2000 paired 30x30 block resamples",
        ),
    )
    models = {key: [restore(row, key) for row in trial] for key, trial in finalists.items()}
    data, s = split("held")
    x, y, m = data
    with np.load(OLD / "sample2018.npz") as h:
        meta = h["meta"]
        assert area()[1][meta[:, 0], meta[:, 1]].all()
    for year in range(2014, 2018):
        with np.load(D / f"raw{year}.npz") as h:
            for key in ("meta", "donor_meta"):
                r, c = h[key][:, :2].T
                assert area()[0][r, c].all()
    assert not np.isfinite(x[:, :, 12][m]).any()
    blended = tensors(data)
    hidden = y.copy()
    hidden[m] = 0.75
    assert torch.equal(tensors((x, hidden, m))[0], blended[0])
    p = blended[0][blended[-2]].cpu().numpy()
    predictions = dict(
        linear=s["linear"], same=s["same"], cross=s["cross"], weighted=p[:, 23] + p[:, 19]
    )
    for key, group in models.items():
        inputs = blended if key == "blend" else pack(data)
        values = []
        for net, row in zip(group, finalists[key]):
            out = infer(net, inputs)
            predictions[row["name"]] = out
            values.append(out)
        predictions[key] = np.mean(values, axis=0)
    np.testing.assert_allclose(
        reconstruct(x[:80], models["blend"])[m[:80]],
        predictions["blend"][: m[:80].sum()],
        atol=1e-6,
    )
    assert all(np.isfinite(a).all() for a in predictions.values())
    i, t = s["row"], s["day"]
    q = meta[i, 2] % 100
    day = np.arange(31)
    obs = np.isfinite(x[i, :, 12])
    l = np.where(obs & (day < t[:, None]), day, -1).max(1)
    r = np.where(obs & (day > t[:, None]), day, 31).min(1)
    assert np.array_equal(r - l - 1, s["gap"])
    anynear = (np.isfinite(x).any(2)[i] & (day > l[:, None]) & (day < r[:, None])).any(1)
    seen = np.isfinite(x[i, t]).any(1)
    j = s["gap"] >= LONG_GAP_DAYS
    groups = dict(
        all=s["gap"] > 0,
        long=j,
        short=~j,
        very_long=s["gap"] >= 14,
        empty=j & ~anynear,
        other=j & anynear & ~seen,
        today=j & seen,
    )
    for k in range(4):
        groups[f"quarter_start{k + 1}"] = j & ((q - 1) // 3 == k)
    events = []
    for row, left in np.unique(np.c_[i[j], l[j]], axis=0):
        where = np.flatnonzero((i == row) & (l == left))
        if len(where) != s["gap"][where[0]]:
            continue
        true = s["y"][where]
        peak = true.argmax()
        if peak == 0 or peak == len(true) - 1 or true[peak] <= max(true[0], true[-1]):
            continue
        events.append(
            {
                key: [
                    int(abs(a[where].argmax() - peak)),
                    float(abs(a[where][peak] - a[where][0] - true[peak] + true[0])),
                ]
                for key, a in predictions.items()
            }
        )
    save(
        "event_check.json",
        dict(
            n=len(events),
            metrics=["peak_day_absolute_error", "rise_error_at_reference_peak"],
            mean={k: np.mean([z[k] for z in events], axis=0) for k in predictions}
            if events
            else {},
        ),
    )
    rows = {}
    for label, k in groups.items():
        e = {name: abs(a[k].astype(float) - s["y"][k]) for name, a in predictions.items()}
        row = dict(
            n=k.sum(),
            blocks=len(np.unique(s["idx"][k])),
            **{name: err.mean() for name, err in e.items()},
        )
        for ref in ["cross", "weighted", "cnn"]:
            diff = e["blend"] - e[ref]
            row[ref + "_ci"] = interval(diff, s["idx"][k])
        rows[label] = row
        print(
            label,
            row["n"],
            [round(row[n], 7) for n in ["cross", "weighted", "cnn", "blend"]],
            row["cross_ci"],
        )
    save("scores.json", rows)
    print("long", rows["long"], "events", len(events))
    np.savez_compressed(
        D / "validation.npz",
        **predictions,
        truth=s["y"],
        row=i,
        day=t,
        gap=s["gap"],
        block=s["idx"],
    )
    save(
        "progress.json",
        dict(
            stage="validated",
            checks="historical reference, masks, spatial isolation, inference, finite values",
        ),
    )


if __name__ == "__main__":
    run()
