"""Replay frozen checkpoints, verify score alignment and compare paired FY errors."""
import json

import numpy as np
import torch

from fy3c.io import csvout, js
from fy3c.metrics import interval
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device
from fy3c_december import (
    CNN, CNN_SETTINGS, CONFIG, D, GATES, REF, SETTINGS, SUPPORT, inputs, predict, restore,
)


def replay():
    for stage in ("cnn", "capacity"):
        runs = json.loads((D / f"{stage}_frozen.json").read_text())
        assert len(runs) == 6
        for run in runs:
            curve = json.loads((D / f"{run['mode']}_{run['seed']}_curve.json").read_text())
            assert len(curve) == run["stop"]
            assert run["selected"] == min(curve, key=lambda r: r["dev"])
    with np.load(REF / "held_predictions.npz") as f:
        p = {k: f[k] for k in ["same", "linear", "no_residual"] + [f"no_residual_{s}" for s in SEEDS]}
    for cnn in (True, False):
        CONFIG.update(CNN_SETTINGS if cnn else SETTINGS)
        d = inputs("2019", cnn)
        valid = d["n91"] > 0
        data = torch.as_tensor(d["z"], device=DEVICE)
        for arm in CNN if cnn else GATES:
            mask = (d["z"][..., 25:50] > 0).any((1, 2)) if arm == "direct91" else valid
            assert mask[valid].all()
            for s in SEEDS:
                if cnn:
                    data[:, :, 50] = 0
                    if arm == "res91":
                        data[torch.as_tensor(valid,device=DEVICE), 30:61, 50] = torch.as_tensor(d[s],device=DEVICE)
                v = predict(restore(arm, s), data)
                assert np.isfinite(v[mask]).all()
                v[~mask] = np.nan
                p[f"{arm}_{s}"] = v
            p[arm] = np.mean([p[f"{arm}_{s}"] for s in SEEDS], axis=0)
        del data
    with np.load(SUPPORT / "mix2019.npz") as raw:
        for k in ("meta", "length", "score"):
            np.testing.assert_array_equal(raw[k], d[k])
        kind = raw["kind"]
    with np.load(SUPPORT / "frozen_held.npz") as old:
        for key in ["same", "linear"]:
            np.testing.assert_allclose(old[key+"91"][valid], p[key][valid], atol=1e-6)
        p["old_direct31"], p["old_res31"] = old["CNN"], old["CR"]
    i, t = np.where(d["score"])
    meta = d["meta"][i]
    block = meta[:, 0] // 30 * 50 + meta[:, 1] // 30
    length = d["length"][i]
    gap = d["gap"][i, t]
    long = np.isin(length, [30,45,60])
    assert long.sum() == 28946 and (long & valid[i]).sum() == 28258
    y = d["truth"][i,t].astype(float)
    predictions = {k:v[i,t] for k,v in p.items()}
    np.savez_compressed(D/"held_points.npz", window=i, day=t, meta=meta, truth=y, block=block,
                        n31=d["n31"][i], n91=d["n91"][i], kind=kind[i], length=length, gap=gap, **predictions)
    use = valid[i]
    groups = dict(
        long=long, days30=length==30, days45=length==45, days60=length==60,
        center=long & (kind[i]==1), local=long & (kind[i]==2), patch=long & (kind[i]==3),
        empty31=long & (d["n31"][i]==0), common31=long & (d["n31"][i]>0),
        donor=length==0, donor_long=(length==0)&(gap>=30), donor_short=(length==0)&(gap<7),
        shorter=(length>0)&(length<30),
    )
    rows = []
    for name, selection in groups.items():
        m = selection & use
        grid_day = np.column_stack((meta[m,:2], meta[m,2]+t[m]-15))
        _, ix = np.unique(grid_day, axis=0, return_inverse=True)
        for arm in ["linear", "same", "no_residual", *CNN, *GATES] + (
            ["old_direct31","old_res31"] if name=="common31" else []
        ):
            a = predictions[arm][m]
            assert np.isfinite(a).all()
            e = abs(a-y[m])
            delta = e-abs(predictions["no_residual"][m]-y[m])
            lo, hi = interval(delta,block[m])
            r = dict(group=name, model=arm, n=int(m.sum()), total=int(selection.sum()),
                     blocks=len(np.unique(block[m])), unique=len(np.unique(ix)), mae=e.mean(),
                     unique_mae=(np.bincount(ix, weights=e)/np.bincount(ix)).mean(),
                     rmse=np.sqrt((e**2).mean()), outside01=int(((a<0)|(a>1)).sum()),
                     delta=delta.mean(),lo=lo,hi=hi)
            for s in SEEDS:
                if f"{arm}_{s}" in predictions:
                    r[str(s)] = abs(predictions[f"{arm}_{s}"][m]-y[m]).mean()
            rows.append(r)
            if name in ["long","patch","common31"]:
                print(name,arm,r["n"],np.round([r["mae"],r["delta"],lo,hi],7))
    assert rows[0]["blocks"] == 60 and rows[2]["unique"] == 26765
    assert abs(rows[2]["mae"] - 0.015926845) < 1e-7
    csvout(D/"held_scores.csv",rows)
    extra = []
    for name,sel in [("long",long),("donor",length==0)]:
        m = sel & ~use
        both = m & np.isfinite(predictions["old_direct31"]) & np.isfinite(predictions["direct91"])
        for arm in ["old_direct31","direct91"]:
            a = predictions[arm]
            idx = m & np.isfinite(a)
            extra.append(dict(group=name, arm=arm, total=int(m.sum()), available=int(idx.sum()),
                              mae=abs(a[idx]-y[idx]).mean(), common=int(both.sum()),
                              common_mae=abs(a[both]-y[both]).mean()))
    print(extra)
    csvout(D/"no91.csv",extra)
    js(D/"status.json",dict(state="scored", primary=28258, extra=688, seeds=SEEDS))


if __name__ == "__main__":
    configure_device(B2_MEMORY_FRACTION)
    replay()
