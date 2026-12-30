"""Paired comparison and inference-only sensitivity to changing neighbor layout."""
import numpy as np
import torch

from fy3c.io import csvout
from fy3c.metrics import interval
from fy3c_space import (D,SEEDS,prepare,tensor,apply,restore_space,DEVICE,EXPERIMENTS,
                        configure_device,B2_MEMORY_FRACTION)


def check():
    configure_device(B2_MEMORY_FRACTION)
    d = prepare("2019")
    p = dict(np.load(D/"held_points.npz"))
    positions = np.delete(np.arange(25),12)
    rows = []
    groups = dict(long=p["length"]>=30, donor=p["length"]==0,
                  near=(p["length"]>=30)&(p["neighbors"]>0),
                  center=(p["length"]>=30)&(p["kind"]==1),
                  local=(p["length"]>=30)&(p["kind"]==2))
    def compare(tag,a,b):
        for name,m in groups.items():
            e = abs(a[m]-p["truth"][m])
            diff = e-abs(b[m]-p["truth"][m])
            lo,hi = interval(diff,p["block"][m])
            rows.append(dict(test=tag,group=name,n=int(m.sum()),mae=e.mean(),
                             delta=diff.mean(),lo=lo,hi=hi))
    compare("attention_minus_partial",p["attention"],p["partial"])
    # Keep center and distance rings fixed. Move whole feature vectors (including
    # their position channels) and masks together, disturbing convolutional adjacency.
    dist = (positions//5-2)**2+(positions%5-2)**2
    for seed in (11,22,33):
        rng = np.random.default_rng(seed)
        perm = np.arange(25)
        for r in np.unique(dist):
            ring = positions[dist==r]
            perm[ring] = rng.permutation(ring)
        results = []
        for s in SEEDS:
            x = tensor(d,s)
            x[:2] = [a[:,torch.as_tensor(perm,device=DEVICE)] for a in x[:2]]
            if seed==11:
                np.testing.assert_allclose(apply(restore_space("attention",s),x),
                                           p[f"attention_{s}"],atol=2e-6)
            results.append(apply(restore_space("partial",s),x))
        compare(f"shuffle_{seed}_minus_partial",np.mean(results,axis=0),p["partial"])
    csvout(D/"layout.csv",rows)
    with np.load(EXPERIMENTS/"fy3c_climate_v1/details/held_points.npz") as f:
        sel = f["n91"]>0
        np.testing.assert_array_equal(f["truth"][sel],p["truth"])
        np.testing.assert_array_equal(f["window"][sel],p["i"])
        np.testing.assert_array_equal(f["day"][sel],p["t"])
        baseline = f["v3_prior"]
        blocks = f["block"]
        truth = f["truth"]
        full = []
        for name,m in [("long",f["length"]>=30),("donor",f["length"]==0)]:
            j = m & np.isfinite(baseline)
            for arm in ["wide","attention","partial"]:
                a = baseline.copy()
                a[sel] = p[arm]
                e = abs(a[j]-truth[j])
                delta = e-abs(baseline[j]-truth[j])
                lo,hi = interval(delta,blocks[j])
                full.append(dict(group=name,method=arm,n=int(j.sum()),total=int(m.sum()),
                                 mae=e.mean(),delta=delta.mean(),lo=lo,hi=hi))
    csvout(D/"with_prior.csv",full)
    for row in rows+full:
        if row["group"] in ["long","donor","near"]:
            print(row)


if __name__=="__main__":
    check()
