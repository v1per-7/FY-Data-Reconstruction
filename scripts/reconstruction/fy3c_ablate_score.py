"""Compare the retrained study arms without choosing weights on the held set."""

import json
import sys

import numpy as np
import torch
from fy3c.io import csvout, js
from fy3c.metrics import interval
from fy3c.models.adaptive import AdaptiveIF
from fy3c.models.spatial_fusion import KEEP, independent_features
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device, guard
from fy3c.support_data import D as SUPPORT
from fy3c.windows import view
from fy3c_ablate_train import ARMS, OLD, D, dataset, strip
from fy3c_adaptive_train import evaluate, load


def restore(arm, seed):
    if arm == "learn":
        model = AdaptiveIF("learn")
        root = OLD
    else:
        model = ARMS[arm](arm)
        root = D
    model.load_state_dict(
        torch.load(root / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return model.to(DEVICE).eval()


def verify():
    runs = json.loads((D / "frozen.json").read_text())
    assert len(runs) == 6
    for arm in ARMS:
        dev = dataset("2018", arm)
        for seed in SEEDS:
            net = restore(arm, seed)
            s = next(r["selected"] for r in runs if r["seed"] == seed and r["mode"] == arm)
            curve = json.loads((D / f"{arm}_{seed}_curve.json").read_text())
            assert s == min(curve, key=lambda c: c["dev"])
            np.testing.assert_allclose(
                evaluate(net, dev), [s[k] for k in ["long", "donor", "shorter"]], atol=2e-7
            )
    # Independently verify training and dev feature caches at both ends of each year.
    for name in ("2018", "mix"):
        with np.load(SUPPORT / f"{name}_data.npz") as f, np.load(OLD / f"{name}.npz") as a:
            idx = np.linspace(0, len(f["x"]) - 1, 256).astype(int)
            np.testing.assert_array_equal(
                independent_features(f["x"][idx]), np.take(a["z"][idx], KEEP, axis=-1)
            )


@torch.inference_mode()
def score(key):
    legacy = key == "legacy"
    label = "legacy" if legacy else "held"
    data = load(key)
    valid = data["n91"] > 0
    if legacy:
        raw = view(2019)[1]
    else:
        with np.load(SUPPORT / "mix2019.npz") as f:
            raw = f["raw"]
            kind = f["kind"]
            np.testing.assert_array_equal(f["score"], data["score"])
            np.testing.assert_array_equal(f["meta"], data["meta"])
    assert not (raw[:, 30:61, 12][data["score"]] >= 0).any()
    with np.load(OLD / f"{label}_predictions.npz") as f:
        p = {k: f[k] for k in ["learn", "same", "qual", "linear"] + [f"learn_{s}" for s in SEEDS]}
    # All test features of the compact model rebuilt without an IF checkpoint.
    clean = np.concatenate(
        [independent_features(raw[i : i + 128]) for i in range(0, len(raw), 128)]
    )
    np.testing.assert_array_equal(clean, strip(data["z"], "spatial"))
    for arm in ["learn", *ARMS]:
        z = clean if arm == "spatial" else strip(data["z"], arm)
        outputs = []
        for s in SEEDS:
            net = restore(arm, s)
            batches = []
            for x in torch.from_numpy(z).split(256):
                guard()
                batches.append(net(x.to(DEVICE)).cpu().numpy())
            v = np.concatenate(batches)
            v[~valid] = np.nan
            if arm == "learn":
                np.testing.assert_allclose(v, p[f"learn_{s}"], atol=2e-7)
            p[f"{arm}_{s}"] = v
            outputs.append(v)
        mean = np.mean(outputs, axis=0)
        if arm == "learn":
            np.testing.assert_allclose(mean, p[arm], atol=2e-7)
        else:
            p[arm] = mean
    assert "official_imputeformer.model" not in sys.modules
    i, t = np.where(data["score"] & valid[:, None])
    y = data["truth"][i, t].astype(float)
    m = data["meta"][i]
    block = m[:, 0] // 30 * 50 + m[:, 1] // 30
    gap = data["gap"][i, t]
    if legacy:
        groups = {"long": gap >= 7, "short": gap < 7, "all": i >= 0}
    else:
        length = data["length"][i]
        long = length >= 30
        groups = dict(
            long=long,
            days30=length == 30,
            days45=length == 45,
            days60=length == 60,
            center=long & (kind[i] == 1),
            local=long & (kind[i] == 2),
            patch=long & (kind[i] == 3),
            near=long & (p["qual"][i, t] > 0),
            none=long & (p["qual"][i, t] == 0),
            empty=long & (data["n31"][i] == 0),
            donor=length == 0,
            donor_long=(length == 0) & (gap >= 30),
            donor_short=(length == 0) & (gap < 7),
            all=i >= 0,
        )
    np.savez_compressed(D / f"{label}_predictions.npz", **p)
    rows = []
    for name, j in groups.items():
        r = dict(group=name, n=int(j.sum()), blocks=len(np.unique(block[j])))
        ids = np.column_stack((m[j, :2], m[j, 2] + t[j] - 15))
        _, ix = np.unique(ids, axis=0, return_inverse=True)
        r["unique"] = len(np.unique(ix))
        err = {}
        for tag, pred in p.items():
            if tag == "qual":
                continue
            a = pred[i[j], t[j]]
            e = abs(a - y[j])
            assert np.isfinite(e).all()
            r[tag] = e.mean()
            err[tag] = e
            if tag in ["learn", *ARMS]:
                r[tag + "_unique"] = np.mean(np.bincount(ix, weights=e) / np.bincount(ix))
                r[tag + "_invalid"] = int(((a < 0) | (a > 1)).sum())
                r[tag + "_rmse"] = np.sqrt((e**2).mean())
                r[tag + "_clip"] = abs(a.clip(0, 1) - y[j]).mean()
        for a, b in [
            ("spatial", "learn"),
            ("no_residual", "learn"),
            ("spatial", "no_residual"),
            ("spatial", "same"),
        ]:
            delta = err[a] - err[b]
            k = a + "_vs_" + b
            r[k] = delta.mean()
            r[k + "_lo"], r[k + "_hi"] = interval(delta, block[j])
            r[k + "_pct"] = 100 * delta.mean() / r[b]
        rows.append(r)
        print(
            label,
            name,
            r["n"],
            np.round(
                [
                    r[k]
                    for k in [
                        "learn",
                        "no_residual",
                        "spatial",
                        "spatial_vs_learn_lo",
                        "spatial_vs_learn_hi",
                    ]
                ],
                7,
            ),
            round(r["spatial_vs_learn_pct"], 3),
            flush=True,
        )
    assert rows[0]["n"] == (7093 if legacy else 28258)
    csvout(D / f"{label}_scores.csv", rows)
    print("primary", rows[0], flush=True)


if __name__ == "__main__":
    configure_device(B2_MEMORY_FRACTION)
    verify()
    for key in ["2019", "legacy"]:
        score(key)
    js(
        D / "checks.json",
        dict(
            status="complete",
            replay="all three seeds",
            clean_features="rebuilt and matched both panels",
            loaded_imputeformer=False,
        ),
    )
