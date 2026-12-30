"""Frozen FY reconstructions, separate source gate and spatially split interval calibration."""
import json
import numpy as np
import torch
from torch import nn
from fy3c.io import js, csvout
from fy3c.metrics import interval
from fy3c.paths import EXPERIMENTS
from fy3c.models.adaptive import AdaptiveIF
from fy3c_december import restore, inputs, SEEDS
from fy3c_space import D as SPACE, restore_space, apply, tensor
from fy3c_climate import D as CLIMATE, prior

D = EXPERIMENTS / "fy3c_trust_v1" / "details"
CFG = dict(split_seed=20261216,seeds=SEEDS,dev="2018 spatial 60/15/25 fit/selection/calibration",
           evaluation="2019 historical held-only replay",epochs=50,patience=8,batch=512,lr=.003,
           model="two independent 32-16 SiLU MLPs; masked 3-source simplex and log absolute-error scale",
           sources=["linear91","frozen V3 plus attention","2014-17 seasonal prior"],
           calibration="90% absolute normalized residual by availability group, rank ceil(.90*(n+1))",
           pick="2018 selection pooled MAE. Baseline is V3+attention then climate when n91=0",
           optimizer="AdamW wd=0.0001 clip=1",loss="gate SmoothL1 beta=.004; scale Laplace NLL")


@torch.no_grad()
def build(year):
    file = CLIMATE / ("inputs_2018.npz" if year==2018 else "held_points.npz")
    with np.load(file) as f:
        d = dict(f)
    with np.load(SPACE/f"points_{year}.npz") as f:
        sp = dict(f)
    mask = d["n91"]>0
    for k,j in [("i","window"),("t","day"),("meta","meta"),("y","truth")]:
        np.testing.assert_array_equal(sp[k],d[j][mask])
    raw = inputs(str(year),False)
    z = torch.from_numpy(raw["z"])
    i,t = sp["i"],sp["t"]
    alpha, spatial = [], []
    for s in SEEDS:
        net = restore("wide",s)
        vx,weights,_,_ = AdaptiveIF.forward(net,z,diagnose=True,disable_if=True)
        np.testing.assert_allclose(vx.numpy()[i,t],sp[str(s)],atol=1e-6)
        alpha.append(weights.numpy()[i,t])
        spatial.append(apply(restore_space("attention",s),tensor(sp,s)))
    weight = np.zeros((len(mask),3))
    weight[mask] = np.mean(alpha,0)
    np.testing.assert_allclose(weight.sum(1),mask,atol=2e-6)
    clim,source = prior(d,"mean7")
    linear = np.full(len(mask),np.nan)
    linear[mask] = raw["z"][i,t,2,32]
    combination = np.full(len(mask),np.nan)
    combination[mask] = np.mean(spatial,0)
    if year==2019:
        with np.load(SPACE/"held_points.npz") as p:
            np.testing.assert_allclose(combination[mask],p["attention"],atol=1e-6)
            combination[mask] = p["attention"]
        np.testing.assert_allclose(linear[mask],d["linear"][mask],atol=1e-6)
        np.testing.assert_allclose(clim,d["prior"])
    values = np.column_stack((linear,combination,clim))
    available = np.isfinite(values)
    baseline = np.where(mask,combination,clim)
    count = np.zeros(len(mask),int)
    count[mask] = sp["m"].sum(1)
    context = np.zeros((len(mask),12))
    context[mask] = sp["context"]
    agreement = np.zeros((len(mask),2))
    agreement[mask,0] = np.std(spatial,0)/.01
    agreement[mask,1] = abs(combination[mask]-np.mean([sp[str(s)] for s in SEEDS],0))/.01
    # Only attributes computable after masking. No coordinates, panel, missing length label or truth.
    sd = np.select([source=="mean"+str(k) for k in (7,15,30)],
                   [d["sd"+str(k)] for k in (7,15,30)],default=0)
    features = np.column_stack((context,weight,agreement,available,values/.3,
                                 (linear-combination)/.05,(combination-clim)/.05,
                                 abs(combination-clim)/.05,d["n31"]/31,d["n91"]/91,
                                 sd/.05,d["years7"]/4,d["years15"]/4,d["years30"]/4,
                                 d["days7"]/60,d["harm_months"]/12,
                                 abs(d["mean7"]-d["mean30"])/.05,
                                 abs(clim-d["harmonic"])/.05,
                                 source=="harmonic",source=="mean7",source=="mean15"))
    x = np.nan_to_num(features).clip(-6,6).astype("f")
    group = np.where(~mask,0,np.where(count>0,2,1))
    result = dict(x=x,values=values,valid=available,base=baseline,window_weight=weight,
                  group=group,neighbors=count,source=source)
    for k in ("window","day","block","meta","index","n91","n31","kind","length","truth","gap"):
        result[k] = d[k]
    print(year,len(mask),x.shape,available.any(1).sum(),flush=True)
    return result


def split(block):
    b = np.random.default_rng(CFG["split_seed"]).permutation(np.unique(block))
    return np.select([np.isin(block,x) for x in np.split(b,[int(.6*len(b)),int(.75*len(b))])],
                     [0,1,2],default=-1)


class Head(nn.Module):
    def __init__(self,n,kind):
        super().__init__()
        self.kind = kind
        self.net = nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),
                                 nn.Linear(16,3 if kind=="gate" else 1))
        if kind=="gate":
            with torch.no_grad():
                self.net[-1].bias.copy_(torch.tensor([-2.,1.,-1.]))

    def forward(self,x,a,v):
        h = self.net(x)
        if self.kind=="gate":
            w = h.masked_fill(~a,-1e6).softmax(1)*a
            return (w*v).sum(1),w
        return .001+.02*nn.functional.softplus(h[:,0]),None


def arrays(d,kind):
    x = d["x"]
    if kind=="scale":
        x = np.column_stack((x,d["pred"]/.3,d["weights"]))
    return torch.tensor(x,dtype=torch.float32),torch.tensor(d["valid"]),torch.tensor(
        np.nan_to_num(d["values"]),dtype=torch.float32)


def fit(d,kind,s):
    torch.manual_seed(s)
    rng = np.random.default_rng(s)
    inputs3 = arrays(d,kind)
    net = Head(inputs3[0].shape[1],kind)
    opt = torch.optim.AdamW(net.parameters(),lr=CFG["lr"],weight_decay=.0001)
    ok = np.isfinite(d["base"])
    if kind=="gate":
        ok &= d["n91"]>0
    train = np.flatnonzero(ok&(d["split"]==0))
    dev = np.flatnonzero(ok&(d["split"]==1))
    truth = torch.tensor(d["truth"] if kind=="gate" else abs(d["truth"]-d["pred"]),dtype=torch.float32)
    key = f"{kind}_{s}"
    def loss(idx,validate=False):
        out,_ = net(*(x[idx] for x in inputs3))
        if kind=="scale":
            return (out.log()+truth[idx]/out).mean()
        if validate:
            return (out-truth[idx]).abs().mean()
        return nn.functional.smooth_l1_loss(out,truth[idx],beta=.004)
    best,history = np.inf,[]
    for epoch in range(1,CFG["epochs"]+1):
        total = 0.
        for idx in torch.as_tensor(rng.permutation(train)).split(CFG["batch"]):
            opt.zero_grad(set_to_none=True)
            val = loss(idx)
            val.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += val.item()*len(idx)
        with torch.no_grad():
            metric = float(loss(dev,True))
        history.append(dict(epoch=epoch,train=total/len(train),dev=metric))
        if metric<best:
            best,chosen = metric,epoch
            torch.save(net.state_dict(),D/f"{key}.pt")
        if epoch-chosen>=CFG["patience"]:
            break
    js(D/f"{key}_curve.json",history)
    return dict(seed=s,kind=kind,epoch=chosen,dev=best)


@torch.no_grad()
def predict(d,kind):
    args = arrays(d,kind)
    out = []
    for s in SEEDS:
        net = Head(args[0].shape[1],kind)
        net.load_state_dict(torch.load(D/f"{kind}_{s}.pt",weights_only=True,map_location="cpu"))
        v,w = net(*args)
        out.append((w if kind=="gate" else v).numpy().astype(float))
    if kind=="gate":
        d["weights"] = np.mean(out,0)
        d["pred"] = (d["weights"]*np.nan_to_num(d["values"])).sum(1)
        d["pred"][~np.isfinite(d["base"])] = np.nan
        np.testing.assert_allclose(d["weights"].sum(1),np.isfinite(d["base"]),atol=1e-6)
        assert (d["weights"][~d["valid"]]==0).all()
    else:
        d["scale"] = np.mean(out,0)
        assert np.isfinite(d["scale"][np.isfinite(d["pred"])]).all()


def quantile(x):
    rank = int(np.ceil(.9*(len(x)+1)))
    assert 1<=rank<=len(x)
    return float(np.partition(x,rank-1)[rank-1])


def calibrate(d):
    cal = (d["split"]==2)&np.isfinite(d["pred"])
    err = abs(d["pred"]-d["truth"])
    q = []
    for j in range(3):
        g = cal&(d["group"]==j)
        q.append(quantile(err[g]/d["scale"][g]))
    return dict(q=q,constant=quantile(err[cal]),
                cuts=np.quantile(d["scale"][cal]*np.array(q)[d["group"][cal]],[.2,.4,.6,.8]).tolist())


def train():
    D.mkdir(exist_ok=True,parents=True)
    js(D/"config.json",CFG)
    js(D/"status.json",dict(state="training"))
    d = build(2018)
    d["split"] = split(d["block"])
    runs = [fit(d,"gate",s) for s in SEEDS]
    predict(d,"gate")
    m = (d["split"]==1)&np.isfinite(d["base"])
    mae = {k:float(abs(d[k][m]-d["truth"][m]).mean()) for k in ["pred","base"]}
    use = min(mae,key=mae.get)
    print(mae,use,flush=True)
    d["gate"] = d["pred"].copy()
    d["pred"] = d[use]
    runs += [fit(d,"scale",s) for s in SEEDS]
    predict(d,"scale")
    policy = dict(runs=runs,selected=use,dev_mae=mae,**calibrate(d))
    np.savez_compressed(D/"dev.npz",**d)
    js(D/"frozen.json",policy)
    print(policy,flush=True)
    js(D/"status.json",dict(state="frozen"))


if __name__=="__main__":
    torch.set_num_threads(2)
    train()
