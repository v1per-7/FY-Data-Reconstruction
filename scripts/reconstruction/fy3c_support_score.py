"""Score only frozen runs. Daily scores share precisely the same targets."""

import numpy as np
import torch
from fy3c.io import csvout, js
from fy3c.metrics import interval
from fy3c.models.residual import model_for
from fy3c.observations import composite
from fy3c.paths import B
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device
from fy3c.support_data import D
from fy3c.support_models import bases
from fy3c_support_train import CFG, load, predict, tensors


def predictions(data, label):
    arrays = tensors(data)
    valid = data["n91"] > 0
    predictions = {}
    for group in ["control", "mix"]:
        outputs = []
        for seed in SEEDS:
            name = f"{group}_{seed}"
            assert (D / f"{name}.json").exists()
            net = model_for(CFG["tag"], DEVICE)
            net.load_state_dict(
                torch.load(D / f"{name}.pt", map_location=DEVICE, weights_only=True)
            )
            output = predict(net, arrays, valid)
            outputs.append(output)
            predictions[name] = output
        predictions[group] = np.mean(outputs, axis=0)
    predictions["linear"], predictions["same"], predictions["qual"] = [
        np.concatenate(items)[:, 30:61]
        for items in zip(
            *(bases(composite(data["x"][i : i + 128])) for i in range(0, len(valid), 128))
        )
    ]
    for name, p in predictions.items():
        if name != "qual":
            assert np.array_equal(np.isfinite(p).all(1), valid)
    np.savez_compressed(D / (label + "_predictions.npz"), **predictions)
    return predictions


def summary(data, p, kind, label):
    i, t = np.where(data["score"])
    m = data["meta"][i]
    block = m[:, 0] // 30 * 50 + m[:, 1] // 30
    y = data["truth"][i, t]
    length = data["length"][i]
    gap = data["gap"][i, t]
    anchor = data["n31"][i]
    ok = data["n91"][i] > 0
    long = length >= 30
    donor = length == 0
    core = kind[i]
    groups = dict(
        all=length >= 0,
        long=long,
        donor=donor,
        donor_short=donor & (gap < 7),
        donor_long=donor & (gap >= 30),
        artificial_short=(length > 0) & (length < 30),
        days30=length == 30,
        days45=length == 45,
        days60=length == 60,
        center=long & (core == 1),
        local=long & (core == 2),
        patch=long & (core == 3),
        supported=long & (anchor >= 5),
        sparse=long & (anchor > 0) & (anchor < 5),
        empty=long & (anchor == 0),
        recovered=long & (anchor < 5),
        original_sparse=long & (m[:, 3] < 6),
        near=long & (p["qual"][i, t] > 0),
        none=long & (p["qual"][i, t] == 0),
    )
    rows = []
    # Each row is a hidden FY label within a window. The unique-date estimate is a sensitivity check.
    for name, mask in groups.items():
        j = mask & ok
        if not j.any():
            continue
        ref = y[j].astype(float)
        row = dict(
            group=name,
            total=mask.sum(),
            old_n=(mask & (anchor >= 5)).sum(),
            n=j.sum(),
            windows=len(np.unique(i[j])),
            blocks=len(np.unique(block[j])),
        )
        errors = {}
        grid_day = np.column_stack((m[j, :2], m[j, 2] + t[j] - 15))
        _, cluster = np.unique(grid_day, axis=0, return_inverse=True)
        row["unique"] = len(np.unique(cluster))
        for key in ("control", "mix", "linear", "same"):
            est = p[key][i[j], t[j]]
            e = abs(est - ref)
            errors[key] = e
            row[key] = e.mean()
            row[key + "_rmse"] = np.sqrt((e**2).mean())
            row[key + "_unique"] = np.mean(np.bincount(cluster, weights=e) / np.bincount(cluster))
            row[key + "_invalid"] = int(((est < 0) | (est > 1)).sum())
            row[key + "_R_pooled"] = np.corrcoef(est, ref)[0, 1]
        for key in ("control", "linear", "same"):
            delta = errors["mix"] - errors[key]
            row[key + "_gain"] = 1 - row["mix"] / row[key]
            row[key + "_delta"] = delta.mean()
            row[key + "_lo"], row[key + "_hi"] = interval(delta, block[j])
        for seed in SEEDS:
            for prefix in ["mix", "control"]:
                k = f"{prefix}_{seed}"
                row[k] = abs(p[k][i[j], t[j]] - ref).mean()
        rows.append(row)
        print(
            label,
            name,
            row["n"],
            *[
                round(row[k], 6)
                for k in (
                    "linear",
                    "same",
                    "control",
                    "mix",
                    "control_gain",
                    "control_lo",
                    "control_hi",
                )
            ],
            flush=True,
        )
    csvout(D / (label + "_metrics.csv"), rows)
    # Compare changes within gaps after demeaning each series, not a climatological anomaly.
    event = []
    for k in np.unique(i[long & ok]):
        score = data["score"][k]
        truth = data["truth"][k, score]
        if len(truth) < 5 or np.ptp(truth) < 0.005:
            continue
        vals = dict(row=k, n=score.sum(), mask=kind[k], days=data["length"][k])
        for key in ["linear", "same", "control", "mix"]:
            pred = p[key][k, score]
            vals[key + "_centered"] = np.abs((pred - pred.mean()) - (truth - truth.mean())).mean()
            vals[key + "_range_error"] = abs(np.ptp(truth) - np.ptp(pred))
            if 0 < truth.argmax() < len(truth) - 1 and np.ptp(pred) > 1.0e-6:
                dates = np.where(score)[0]
                vals[key + "_peak_error"] = abs(dates[pred.argmax()] - dates[truth.argmax()])
        event.append(vals)
    if event:
        csvout(D / (label + "_events.csv"), event)
        shared = [
            a
            for a in event
            if all(key + "_peak_error" in a for key in ["linear", "same", "control", "mix"])
        ]
        js(
            D / (label + "_event_summary.json"),
            dict(
                n=len(event),
                peaks=len(shared),
                **{
                    key: [
                        np.mean([z[key + "_centered"] for z in event]),
                        np.mean([z[key + "_range_error"] for z in event]),
                        np.mean([z[key + "_peak_error"] for z in shared]) if shared else None,
                    ]
                    for key in ["linear", "same", "control", "mix"]
                },
            ),
        )
    return rows


def main():
    configure_device(B2_MEMORY_FRACTION)
    test = load("2019")
    # Refuse partial evaluation so all runs remain blinded until selection.
    assert all((D / f"{g}_{s}.json").exists() for g in ("control", "mix") for s in SEEDS)
    with np.load(D / "mix2019.npz") as f:
        kind = f["kind"]
    p = predictions(test, "held")
    summary(test, p, kind, "held")
    # Historical 7093 long points are a separate sanity check, not used for selection.
    from fy3c.batches import prepare

    x, b, y, m = prepare(2019, 0)
    original = dict(
        x=x,
        base=b,
        truth=y[:, :, 0],
        score=y[:, :, 1] > 0,
        gap=y[:, :, 2],
        meta=m,
        n91=(x[:, :, 12] >= 0).any(-1).sum(1),
        n31=(x[:, 30:61, 12] >= 0).any(-1).sum(1),
        length=np.zeros(len(x), int),
    )
    p = predictions(original, "legacy")
    i, t = np.where(original["score"])
    with np.load(B / "held_predictions.npz") as f:
        np.testing.assert_equal(i, f["window"])
        np.testing.assert_equal(t, f["day"])
        np.testing.assert_equal(f["truth"], y[i, t, 0])
        np.testing.assert_allclose(p["linear"][i, t], f["linear91"], atol=1e-6)
        rows = []
        for name, j in [("all", i >= 0), ("short", y[i, t, 2] < 7), ("long", y[i, t, 2] >= 7)]:
            rows.append(
                dict(
                    group=name,
                    n=j.sum(),
                    historical_IF91=abs(f["IF_2_5_91"] - f["truth"])[j].mean(),
                    **{
                        key: abs(a[i, t] - f["truth"])[j].mean()
                        for key, a in p.items()
                        if key != "qual"
                    },
                )
            )
        assert rows[-1]["n"] == 7093
        csvout(D / "legacy_metrics.csv", rows)
        print(rows[-1])
    js(
        D / "status.json",
        dict(
            status="scored", seeds=SEEDS, run=CFG["tag"], years=[2014, 2015, 2016, 2017, 2018, 2019]
        ),
    )


if __name__ == "__main__":
    main()
