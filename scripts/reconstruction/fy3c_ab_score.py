"""Frozen held-area paired test. Long outage is a separate, controlled stress trial."""

import json

import numpy as np

from fy3c.batches import prepare, tensor
from fy3c.calendar import months, years
from fy3c.inference import predict, stored
from fy3c.io import csvout, js
from fy3c.metrics import LONG_GAP_DAYS, interval
from fy3c.observations import composite
from fy3c.paths import A, B
from fy3c.runtime import B2_MEMORY_FRACTION, SEEDS, configure_device
from fy3c.sampling import area
from fy3c.windows import view


def evaluate(data, stress, sel):
    x, b, labels, meta = data
    m = labels[:, :, 1] > 0
    i, t = np.where(m)
    p = meta[i, :2]
    gap = labels[:, :, 2][m]
    block = p[:, 0] // 30 * 50 + p[:, 1] // 30
    y = labels[:, :, 0][m]
    pred = dict(linear=b[:, :, 0][m], cross=b[:, :, 1][m], MLP=b[:, :, 2][m])
    testing = tensor(data)
    for width in [61, 91]:
        s = (91 - width) // 2
        q = composite(x[:, s : s + width, 12])
        raw = np.stack(
            [
                np.interp(np.arange(width), np.flatnonzero(np.isfinite(r)), r[np.isfinite(r)])
                for r in q
            ]
        )
        pred[f"linear{width}"] = raw[:, 30 - s : 61 - s][m]
    if stress:
        tags = [z["tag"] for z in sel["sizes"] if z["tag"].split("_")[-1] != "31"]
    else:
        tags = list(
            dict.fromkeys(e["tag"] for k in ("arms", "stages", "sizes", "verify") for e in sel[k])
        )
    for tag in tags:
        net = stored(tag)
        pred[tag] = predict(net, testing)[m]
    if not stress:
        winner = sel["winner"]["tag"]
        multi = [pred[winner]]
        for seed in SEEDS[1:]:
            pred[winner + "_" + str(seed)] = predict(stored(winner, seed), testing)[m]
            multi.append(pred[winner + "_" + str(seed)])
        pred["selected"] = np.mean(multi, axis=0)
    assert all(np.isfinite(v).all() for v in pred.values())
    split_name = stress or "held"
    np.savez_compressed(
        B / f"{split_name}_predictions.npz",
        truth=y,
        r=p[:, 0],
        c=p[:, 1],
        date=meta[i, 2] + t - 15,
        window=i,
        day=t,
        gap=gap,
        block=block,
        **pred,
    )
    groups = {"all": m[m]}
    if stress:
        assert (gap == 30).all()
        assert not (x[:, 30:60, 12] >= 0).any()
        if stress == "outage":
            assert not (x[:, 30:60] >= 0).any()
        groups["bracketed61"] = (x[i, 15:30, 12] >= 0).any((1, 2))
        groups["bracketed91"] = (x[i, :30, 12] >= 0).any((1, 2))
    else:
        j = gap >= LONG_GAP_DAYS
        v = (x[:, 30:61] >= 0).any(-1)
        cent = v[i, :, 12]
        day = np.arange(31)
        lo = np.where(cent & (day < t[:, None]), day, -1).max(1)
        hi = np.where(cent & (day > t[:, None]), day, 31).min(1)
        assert np.array_equal(hi - lo - 1, gap)
        has = v[i, t].any(1)
        supported = (v.any(2)[i] & (day > lo[:, None]) & (day < hi[:, None])).any(1)
        zones = np.load(A / "zones.npz")["mode"][p[:, 0], p[:, 1]]
        groups.update(
            long=j,
            short=~j,
            verylong=gap >= 14,
            today=j & has,
            other=j & supported & ~has,
            empty=j & ~supported,
            twosided=j & (lo >= 0) & (hi < 31),
            onesided=j & ((lo < 0) | (hi == 31)),
        )
        groups["long_study"] = j & (zones != 0)
        groups["long_repeated"] = j & np.load(A / "season.npz")["season"][p[:, 0], p[:, 1]]
        groups["long_dom"] = j & (zones >= 4)
        groups["long_lt14"] = j & (gap < 14)
        groups["long_ge21"] = j & (gap >= 21)
        joint = (v & v[:, :, 12:13]).sum(1) >= 2
        usable = v & joint[:, None, :]
        usable[:, :, 12] = False
        groups["today_calibrated"] = j & usable[i, t].any(1)
        groups["unusable"] = j & ~(
            usable.any(2)[i] & (day > lo[:, None]) & (day < hi[:, None])
        ).any(1)
        for yearlength in (61, 91):
            margin = (91 - yearlength) // 2
            bothsides = (x[i, margin:30, 12] >= 0).any((1, 2)) | (lo >= 0)
            bothsides &= (x[i, 61 : 91 - margin, 12] >= 0).any((1, 2)) | (hi < 31)
            groups["rescued" + str(yearlength)] = j & bothsides & ((lo < 0) | (hi == 31))
        for k in range(7):
            groups[f"zone{k}"] = j & (zones == k)
        for k in range(1, 5):
            groups[f"Q{k}"] = j & ((months[meta[i, 2] + t - 15] - 1) // 3 + 1 == k)
        events = []
        for a, left in np.unique(np.c_[i[j], lo[j]], axis=0):
            f = (i == a) & (lo == left)
            actual = y[f]
            if len(actual) != gap[f][0]:
                continue
            peak = actual.argmax()
            if peak in [0, len(actual) - 1] or actual[peak] <= max(actual[0], actual[-1]):
                continue
            event = dict(row=a, day=left + 1, n=len(actual))
            for key in ("MLP", "cross", "selected"):
                est = pred[key][f]
                event[key + "_peak"] = abs(est.argmax() - peak)
                event[key + "_rise"] = abs((est[peak] - est[0]) - (actual[peak] - actual[0]))
                event[key + "_dry"] = abs((est[peak] - est[-1]) - (actual[peak] - actual[-1])) / (
                    len(actual) - 1 - peak
                )
            events.append(event)
        if events:
            csvout(B / "events.csv", events)
            print(
                "events",
                len(events),
                {k: np.mean([e[k] for e in events]) for k in events[0] if "_" in k},
            )
    rows = []
    for key, k in groups.items():
        if k.sum() == 0:
            continue
        errors = {name: abs(y[k].astype(float) - v[k]) for name, v in pred.items()}
        row = dict(
            group=key,
            points=k.sum(),
            blocks=len(set(block[k])),
            pixels=len(np.unique(p[k], axis=0)),
        )
        row.update({n: e.mean() for n, e in errors.items()})
        if not stress:
            delta = errors["selected"] - errors["MLP"]
            row.update(delta=delta.mean(), benefit=1 - row["selected"] / row["MLP"])
            if row["blocks"] >= 2:
                row["lo"], row["hi"] = interval(delta, block[k])
            if key == "long":
                paired = []
                for name, ref in [
                    (name, "MLP")
                    for name in tags + ["selected", "cross", "linear", "linear61", "linear91"]
                ] + [(name, tags[0]) for name in tags[1:]]:
                    e = errors[name] - errors[ref]
                    lci, hci = interval(e, block[k])
                    paired.append(
                        dict(name=name, ref=ref, mae=row[name], delta=e.mean(), lo=lci, hi=hci)
                    )
                csvout(B / "paired_long.csv", paired)
        rows.append(row)
        if key in ("all", "long", "verylong", "empty"):
            print(key, {k: round(float(v), 7) for k, v in row.items() if k != "group"})
    csvout(B / f"{split_name}.csv", rows)
    return rows


def test():
    configure_device(B2_MEMORY_FRACTION)
    assert (B / "status.json").exists()
    sel = json.loads((B / "frozen.json").read_text())
    train, held = area()
    for year in range(2014, 2020):
        with np.load(B / f"{year}.npz") as h:
            coords = h["pool"][:, :2]
            assert (held if year == 2019 else train)[tuple(coords.T)].all()
            assert (years[h["pool"][:, 2] - 45] == year).all() and (
                years[h["pool"][:, 2] + 45] == year
            ).all()
    orig, x, score, meta = view(2019)
    assert (x[:, 30:61, 12][score[:, 30:61]] < 0).all()
    with np.load(B / "2019.npz") as h:
        mask = (
            np.unpackbits(h["valid"][h["donor"][:, 0]], axis=1, count=4550)
            .reshape(x.shape)
            .astype(bool)
        )
        assert np.array_equal(np.where(mask, orig, -1), x)
    rows = evaluate(prepare(2019, 0), False, sel)
    actual = evaluate(prepare(2019, 0, 30), "outage", sel)
    center = evaluate(prepare(2019, 0, "center"), "center", sel)
    with np.load(B / "outage_predictions.npz") as h, np.load(B / "center_predictions.npz") as m:
        for key in ["truth", "r", "c", "date", "gap", "block", "linear61", "linear91"]:
            np.testing.assert_array_equal(h[key], m[key])
    passed = rows[1]["benefit"] >= 0.02 and rows[1]["hi"] < 0 and rows[0]["delta"] <= 0
    js(
        B / "validation.json",
        dict(
            state="complete",
            winner=sel["winner"]["tag"],
            passed=bool(passed),
            all=rows[0],
            long=rows[1],
            outage=actual[0],
            center=center[0],
        ),
    )


if __name__ == "__main__":
    test()
