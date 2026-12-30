"""Compare static and conditional blends, audit held predictions and interval bins."""
import json
import numpy as np
import torch
from fy3c.io import js,csvout
from fy3c.metrics import interval
from fy3c_trust import D, Head, SEEDS, arrays, predict, calibrate, EXPERIMENTS


def mix(d,w):
    b = d["values"][:,1]
    c = d["values"][:,2]
    return np.where(np.isfinite(b+c),b*(1-w)+c*w,d["base"])


def run():
    torch.set_num_threads(2)
    dev = dict(np.load(D/"dev.npz"))
    test = dict(np.load(D/"held_points.npz"))
    p = json.loads((D/"frozen.json").read_text())
    assert p["selected"]=="pred"
    assert not np.intersect1d(dev["block"],test["block"]).size
    sel = (dev["split"]==0)&np.isfinite(dev["base"])
    w = min(np.arange(101)/100,key=lambda a:abs(mix(dev,a)[sel]-dev["truth"][sel]).mean())
    print("fixed climate weight",w)
    fixed = mix(test,w)
    # No visibility of the scenario labels, location or truth in gate or scale head.
    replay = {k:test[k] for k in ["values","valid","x","base"]}
    for kind in ("gate","scale"):
        predict(replay,kind)
    for k in ("pred","weights","scale"):
        np.testing.assert_allclose(replay[k],test[k],atol=2e-7)
    for k in ("x","values","valid"):
        assert len(test[k])==49244
    assert np.isfinite(test["x"]).all()
    assert np.all(test["meta"][:,2]+test["day"]-15==test["index"])
    assert np.allclose(test["low"],test["pred"]-test["radius"],equal_nan=True)
    assert np.allclose(test["high"],test["pred"]+test["radius"],equal_nan=True)
    assert np.all(np.isfinite(test["low"])==np.isfinite(test["base"]))
    with np.load(EXPERIMENTS/"fy3c_climate_v1"/"details"/"held_points.npz") as ref:
        np.testing.assert_array_equal(ref["prior"],test["values"][:,2])
        np.testing.assert_array_equal(ref["truth"],test["truth"])
    weights = []
    for seed in SEEDS:
        net = Head(test["x"].shape[1],"gate")
        net.load_state_dict(torch.load(D/f"gate_{seed}.pt",map_location="cpu",weights_only=True))
        with torch.no_grad():
            weights.append(net(*arrays(test,"gate"))[0].numpy())
    rows = []
    for name,mask in [("long",test["length"]>=30),("donor",test["length"]==0),
                      ("patch",(test["kind"]==3)&(test["length"]>=30))]:
        m = mask&(test["n91"]>0)
        b = test["block"][m]
        y = test["truth"][m]
        e = abs(test["pred"][m]-y)
        baseline = abs(test["base"][m]-y)
        flat = abs(fixed[m]-y)
        lo,hi = interval(e-flat,b)
        spread = []
        for k in np.unique(b):
            ok = b==k
            spread.append((e-baseline)[ok].mean())
        center = lambda x: (x-np.bincount(i,weights=x)[i]/np.bincount(i)[i])
        _,i = np.unique(test["window"][m],return_inverse=True)
        i = i.reshape(-1)
        varied = (np.bincount(i)[i]>=3)&(np.bincount(i,weights=center(y)**2)[i]>1e-12)
        row = dict(group=name,n=m.sum(),base=baseline.mean(),climate_fraction=w,
                   fixed=flat.mean(),learned=e.mean(),lo=lo,hi=hi,
                   blocks=len(spread),improved_blocks=sum(a<0 for a in spread),mean_block_delta=np.mean(spread),
                   varied_points=varied.sum(),centered_base=abs(center(test["base"][m])-center(y))[varied].mean(),
                   centered_learned=abs(center(test["pred"][m])-center(y))[varied].mean())
        row.update({str(s):abs(a[m]-y).mean() for s,a in zip(SEEDS,weights)})
        print(row)
        rows.append(row)
    csvout(D/"robustness.csv",rows)
    js(D/"checks.json",dict(replayed=True,disjoint=True,split_counts=[
        dict(part=k,n=int((dev["split"]==k).sum()),blocks=len(np.unique(dev["block"][dev["split"]==k]))) for k in (0,1,2)]))


if __name__=="__main__":
    run()
