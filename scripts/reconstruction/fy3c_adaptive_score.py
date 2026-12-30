"""Stage 3 paired evaluation and inference-only diagnostics of the selected models."""

import json

import numpy as np
import torch
from fy3c.adaptive import DETAIL as D
from fy3c.io import csvout, js
from fy3c.metrics import interval
from fy3c.models.adaptive import AdaptiveIF
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device, guard
from fy3c.support_data import D as OLD
from fy3c_adaptive_train import MODES, evaluate, load, pack


def restore(mode, seed):
    net = AdaptiveIF(mode)
    net.load_state_dict(torch.load(D / f"{mode}_{seed}.pt", map_location="cpu", weights_only=True))
    return net.to(DEVICE).eval()


@torch.inference_mode()
def forecast(z, net):
    vals = []
    for batch in torch.as_tensor(z).split(256):
        guard()
        x = batch.to(DEVICE)
        p, a, r, w = net(x, diagnose=True)
        off = net(x, disable_if=True)
        vals.append([t.cpu().numpy() for t in [p, a, r, off]])
    return [np.concatenate(v) for v in zip(*vals)]


def freeze():
    runs = json.loads((D / "frozen.json").read_text())["runs"]
    dev = pack(load("2018"))
    for run in runs:
        mode = run["mode"]
        seed = run["seed"]
        curve = json.loads((D / f"{mode}_{seed}_curve.json").read_text())
        assert run["selected"] == min(curve, key=lambda row: row["dev"])
        net = restore(mode, seed)
        test = evaluate(net, dev)
        np.testing.assert_allclose(
            test, [run["selected"][k] for k in ["long", "donor", "shorter"]], atol=2e-7
        )
    scores = {
        m: float(np.mean([r["selected"]["dev"] for r in runs if r["mode"] == m])) for m in MODES
    }
    winner = min(scores, key=scores.get)
    print("dev", scores, winner)
    js(
        D / "policy.json",
        dict(winner=winner, dev=scores, criterion="mean over seeds of balanced 2018 window MAE"),
    )


def compare(key):
    data = load(key)
    label = "held" if key == "2019" else "legacy"
    valid = data["n91"] > 0
    with np.load(OLD / f"{label}_predictions.npz") as f:
        p = {k: f[k] for k in ["linear", "same", "mix", "qual"]}
    for mode in MODES:
        results = []
        for s in SEEDS:
            result = forecast(data["z"], restore(mode, s))
            p[f"{mode}_{s}"] = result[0]
            results.append(result)
        for tag, group in zip(
            [mode, mode + "_alpha", mode + "_delta", mode + "_off"], zip(*results)
        ):
            p[tag] = np.mean(group, axis=0)
        np.testing.assert_allclose(
            p[mode + "_alpha"].sum(-1),
            np.broadcast_to(valid[:, None], data["truth"].shape),
            atol=2e-7,
        )
        if mode != "fixed":
            assert not p[mode + "_alpha"][data["z"][..., 0] == 0].any()
    for name, v in p.items():
        if v.ndim == 2 and name != "qual":
            v[~valid] = np.nan
            assert np.isfinite(v[valid]).all()
    np.savez_compressed(D / f"{label}_predictions.npz", **p)
    i, t = np.where(data["score"])
    y = data["truth"][i, t].astype(float)
    meta = data["meta"][i]
    block = meta[:, 0] // 30 * 50 + meta[:, 1] // 30
    length = data["length"][i]
    gap = data["gap"][i, t]
    n = data["n31"][i]
    ok = valid[i]
    q = p["qual"][i, t]
    if key == "2019":
        with np.load(OLD / "mix2019.npz") as f:
            kind = f["kind"][i]
        long = length >= 30
        donor = length == 0
        groups = dict(
            all=length >= 0,
            long=long,
            donor=donor,
            donor_short=donor & (gap < 7),
            donor_long=donor & (gap >= 30),
            shorter=(length > 0) & (length < 30),
            days30=length == 30,
            days45=length == 45,
            days60=length == 60,
            center=long & (kind == 1),
            local=long & (kind == 2),
            patch=long & (kind == 3),
            supported=long & (n >= 5),
            sparse=long & (n > 0) & (n < 5),
            empty=long & (n == 0),
            near=long & (q > 0),
            none=long & (q == 0),
            common6=long & (n > 0),
            original_sparse=long & (meta[:, 3] < 6),
        )
    else:
        groups = dict(all=i >= 0, short=gap < 7, long=gap >= 7)
    rows = []
    for name, sel in groups.items():
        j = sel & ok
        row = dict(group=name, total=sel.sum(), n=j.sum(), blocks=len(np.unique(block[j])))
        grid_day = np.column_stack((meta[j, :2], meta[j, 2] + t[j] - 15))
        _, ix = np.unique(grid_day, axis=0, return_inverse=True)
        row["unique"] = len(np.unique(ix))
        errors = {}
        for tag, v in p.items():
            if v.ndim != 2 or tag == "qual":
                continue
            pred = v[i[j], t[j]]
            e = abs(pred - y[j])
            errors[tag] = e
            row[tag] = e.mean()
            if tag in ["linear", "same", "mix", *MODES]:
                row[tag + "_rmse"] = np.sqrt(np.mean(e**2))
                row[tag + "_unique"] = np.mean(np.bincount(ix, weights=e) / np.bincount(ix))
                row[tag + "_invalid"] = ((pred < 0) | (pred > 1)).sum()
                row[tag + "_clipped"] = abs(pred.clip(0, 1) - y[j]).mean()
        for tag in ["rule", "learn"]:
            weights = p[tag + "_alpha"][i[j], t[j]]
            for nday, r in zip([31, 61, 91], weights.mean(0)):
                row[f"{tag}_weight{nday}"] = r
        for tag in MODES:
            for ref in ["same", "linear", "mix", "fixed", "rule", tag + "_off"]:
                if tag == ref:
                    continue
                pref = f"{tag}_vs_{ref}"
                delta = errors[tag] - errors[ref]
                row[pref] = delta.mean()
                row[pref + "_lo"], row[pref + "_hi"] = interval(delta, block[j])
        rows.append(row)
        print(
            label,
            name,
            row["n"],
            np.round(
                [
                    row[k]
                    for k in [
                        "linear",
                        "same",
                        "mix",
                        *MODES,
                        "learn_vs_fixed_lo",
                        "learn_vs_fixed_hi",
                    ]
                ],
                6,
            ),
        )
    csvout(D / f"{label}_scores.csv", rows)
    if key == "2019":
        assert rows[1]["n"] == 28258
        np.testing.assert_allclose(rows[1]["mix"], 0.0222107374, atol=1e-7)
    else:
        assert rows[-1]["n"] == 7093


if __name__ == "__main__":
    configure_device(B2_MEMORY_FRACTION)
    freeze()
    for key in ["2019", "legacy"]:
        compare(key)
    js(D / "status.json", dict(complete=True, arms=MODES, runs=9))
