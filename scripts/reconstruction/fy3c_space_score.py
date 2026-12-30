"""Paired evaluation versus frozen V3 including transport and no-support controls."""
import json
import numpy as np
import torch
from fy3c.io import csvout,js
from fy3c.metrics import interval
from fy3c_space import (D,PREV,SEEDS,MODES,CFG,prepare,tensor,restore_space,apply,
                        configure_device,B2_MEMORY_FRACTION)


def main():
    configure_device(B2_MEMORY_FRACTION)
    assert json.loads((D/"config.json").read_text())==CFG
    frozen = json.loads((D/"frozen.json").read_text())
    assert len(frozen)==6
    for r in frozen:
        curve = json.loads((D/f"{r['mode']}_{r['seed']}_curve.json").read_text())
        assert r["selected"]==min(curve,key=lambda k:k["dev"])
    data = prepare("2019")
    with np.load(PREV/"held_points.npz") as f:
        ok = f["n91"]>0
        for key,k in zip(["i","t","meta","length","gap","y"],["window","day","meta","length","gap","truth"]):
            np.testing.assert_array_equal(data[key],f[k][ok])
        pred = {k:f[k][ok] for k in ["wide","same","linear","no_residual"]}
        kind,block = f["kind"][ok],f["block"][ok]
        for s in SEEDS:
            np.testing.assert_allclose(data[str(s)],f[f"wide_{s}"][ok],atol=2e-7)
    avail = data["m"].any(1)
    for mode in MODES:
        for s in SEEDS:
            out = apply(restore_space(mode,s),tensor(data,s))
            np.testing.assert_array_equal(out[~avail],data[str(s)][~avail])
            assert np.isfinite(out).all()
            pred[f"{mode}_{s}"] = out
        pred[mode] = np.mean([pred[f"{mode}_{s}"] for s in SEEDS],0)
        np.testing.assert_allclose(pred[mode][~avail],pred["wide"][~avail],atol=2e-7)
    y = data["y"].astype(float)
    l = data["length"]
    long,donor = l>=30,l==0
    cnt = data["m"].sum(1)
    assert long.sum()==28258 and (long&avail).sum()==19196 and donor.sum()==10224
    groups = dict(long=long,near=long&avail,none=long&~avail,donor=donor,
                  donor_near=donor&avail,donor_long=donor&(data["gap"]>=30),
                  donor_short=donor&(data["gap"]<7),center=long&(kind==1),
                  local=long&(kind==2),patch=long&(kind==3),
                  empty31=long&(data["n31"]==0),days30=l==30,days45=l==45,days60=l==60,
                  one=long&(cnt==1),few=long&(cnt>=2)&(cnt<6),many=long&(cnt>=6))
    np.savez_compressed(D/"held_points.npz",**pred,**{k:data[k] for k in ("i","t","meta","length","n31","gap")},
                        truth=y,block=block,kind=kind,neighbors=cnt)
    rows = []
    for group,m in groups.items():
        if not m.any():
            continue
        meta = data["meta"][m]
        ids = np.column_stack((meta[:,:2],meta[:,2]+data["t"][m]-15))
        _,ix = np.unique(ids,axis=0,return_inverse=True)
        ix = ix.reshape(-1)
        for model in ["linear","same","no_residual","wide",*MODES]:
            a = pred[model][m].astype(float)
            err = abs(a-y[m])
            b = abs(pred["wide"][m]-y[m])
            diff = err-b
            lo,hi = interval(diff,block[m])
            r = dict(group=group,model=model,n=int(m.sum()),blocks=len(np.unique(block[m])),
                     active=int(avail[m].sum()),mae=err.mean(),rmse=np.sqrt((err**2).mean()),
                     outside=int(((a<0)|(a>1)).sum()),bias=(a-y[m]).mean(),
                     unique_mae=(np.bincount(ix,weights=err)/np.bincount(ix)).mean(),
                     gain=-100*diff.mean()/b.mean(),delta=diff.mean(),lo=lo,hi=hi)
            if model in MODES:
                for s in SEEDS:
                    r[f"delta_{s}"] = (abs(pred[f"{model}_{s}"][m]-y[m])-abs(data[str(s)][m]-y[m])).mean()
                if group in ("near","long","donor","patch","local","center","donor_near"):
                    print(group,model,r["n"],np.round([r[k] for k in ("mae","gain","lo","hi")],7))
            rows.append(r)
    csvout(D/"scores.csv",rows)
    js(D/"status.json",dict(state="scored",n=len(y),checked_no_neighbor=True,verified_v3=True))


if __name__=="__main__":
    main()
