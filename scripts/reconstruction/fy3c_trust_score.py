"""Evaluate a frozen 3-source gate and 90% error bands without test tuning."""
import json
import torch
import numpy as np
from fy3c_trust import D,CFG,build,predict,calibrate,split
from fy3c.metrics import interval
from fy3c.io import csvout,js


def evaluate(d,policy):
    d["radius"] = d["scale"]*np.array(policy["q"])[d["group"]]
    d["tier"] = np.digitize(d["radius"],policy["cuts"])+1
    d["tier"][~np.isfinite(d["pred"])] = 0
    d["low"],d["high"] = d["pred"]-d["radius"],d["pred"]+d["radius"]
    y = d["truth"]
    active = np.isfinite(d["pred"])
    assert np.array_equal(active,np.isfinite(d["base"]))
    groups = dict(all=active,long=d["length"]>=30,donor=d["length"]==0)
    for k in ["long","donor"]:
        g = groups[k]
        groups[k+"_common"] = g&(d["n91"]>0)
        groups[k+"_empty"] = g&(d["n91"]==0)
        groups[k+"_near"] = g&(d["neighbors"]>0)
        groups[k+"_none"] = g&(d["neighbors"]==0)&(d["n91"]>0)
    for j,k in enumerate(["center","local","patch"],1):
        groups[k] = groups["long_common"]&(d["kind"]==j)
    groups["short_donor"] = groups["donor"]&(d["gap"]<7)
    groups["long_donor"] = groups["donor"]&(d["gap"]>=30)
    groups["both"] = groups["long_common"]&d["valid"][:,2]
    for length in [30,45,60]:
        groups[str(length)] = (d["length"]==length)&groups["long_common"]
    for j in range(1,6):
        groups[f"tier{j}"] = d["tier"]==j
    rows = []
    for key,m in groups.items():
        a = m&active
        err = abs(y[a]-d["pred"][a])
        old = abs(y[a]-d["base"][a])
        radius = d["radius"][a]
        success = (err<=radius).astype(float)
        w = d["weights"][a].mean(0)
        b = d["block"][a]
        lo,hi = interval(err-old,b)
        c0,c1 = interval(success,b)
        ids = np.column_stack((d["meta"][a,:2],d["index"][a]))
        _,j = np.unique(ids,axis=0,return_inverse=True)
        j = j.reshape(-1)
        um = lambda v: (np.bincount(j,weights=v)/np.bincount(j)).mean()
        r = dict(group=key,total=m.sum(),n=a.sum(),blocks=len(np.unique(b)),unique=len(np.unique(j)),
                 base=old.mean(),mae=err.mean(),gain=100*(1-err.mean()/old.mean()),
                 lo=lo,hi=hi,base_unique=um(old),mae_unique=um(err),
                 linear=w[0],spatial_mix=w[1],climate=w[2],hit=success.mean(),
                 hit_lo=c0,hit_hi=c1,width=2*radius.mean(),fixed_hit=(err<=policy["constant"]).mean(),
                 fixed_width=2*policy["constant"],rmse=np.sqrt((err**2).mean()),
                 bias=(d["pred"][a]-y[a]).mean(),outside=((d["pred"][a]<0)|(d["pred"][a]>1)).sum())
        if (a&(d["n91"]>0)).any():
            r.update(zip(["w31","w61","w91"],d["window_weight"][a&(d["n91"]>0)].mean(0)))
        rows.append(r)
        print(key,r["n"],*[round(float(r[k]),6) for k in ["base","mae","gain","lo","hi","linear","spatial_mix","climate","hit","width","outside"]])
    return rows


def run():
    torch.set_num_threads(2)
    policy = json.loads((D/"frozen.json").read_text())
    dev = dict(np.load(D/"dev.npz"))
    assert all(policy[k]==v for k,v in calibrate(dev).items())
    blocks = [np.unique(dev["block"][dev["split"]==j]) for j in range(3)]
    d = build(2019)
    blocks.append(np.unique(d["block"]))
    assert len(np.unique(np.concatenate(blocks)))==sum(map(len,blocks))
    predict(d,"gate")
    d["gate"] = d["pred"].copy()
    d["pred"] = d[policy["selected"]]
    predict(d,"scale")
    rows = evaluate(d,policy)
    np.testing.assert_allclose([rows[1]["base"],rows[2]["base"]],[.01578868352,.01967953986],atol=1e-7)
    assert rows[1]["n"]==28916 and rows[2]["n"]==17701
    np.savez_compressed(D/"held_points.npz",**d)
    csvout(D/"scores.csv",rows)
    js(D/"status.json",dict(state="scored",block_counts=list(map(len,blocks)),points=len(d["pred"]),
                             available=int(np.isfinite(d["pred"]).sum()),disjoint=True))


if __name__=="__main__":
    run()
