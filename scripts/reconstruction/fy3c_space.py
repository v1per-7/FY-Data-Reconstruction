"""Train spatial additions without changing V3 or the held point panel."""
import json
import numpy as np
import torch

from fy3c.io import js
from fy3c.models.spatial_extra import Refine, neighbors
from fy3c.runtime import configure_device,guard,DEVICE,SEEDS,B2_MEMORY_FRACTION
from fy3c.paths import EXPERIMENTS
from fy3c_december import D as PREV, SUPPORT, restore, predict, inputs

D = EXPERIMENTS/"fy3c_space_v1"/"details"
MODES = ["attention","partial"]
CFG = dict(seeds=SEEDS,models=MODES,train="mix 2014-17, frozen V3 same-seed, n91>0",
           dev="2018 equal mean window MAE over long/donor/short",
           held="2019 reused, scored after freeze",epochs=24,batch=2048,lr=.002,patience=5,
           loss="window balanced Smooth L1 beta .004, double gap>=7, constant inactive points dropped from gradients",
           optimizer="AdamW wd .0001, plateau patience 2 x0.4, clip 1",
           primary="long with calibrated neighbors; overall long and donor as checks; 2000 paired block draws",
           input="5x5 same-day neighbors calibrated on >=2 common visible dates in 91d; no center; zero correction if unavailable")


def prepare(key):
    path = D/f"points_{key}.npz"
    if path.exists():
        return dict(np.load(path))
    d = inputs(key,False)
    with np.load(SUPPORT/f"{key}_data.npz") as h:
        for k in ["meta","score","n91","gap","truth","length"]:
            np.testing.assert_array_equal(h[k],d[k])
        raw = h["x"]
    assert not (raw[:,30:61,12][d["score"]]>=0).any()
    use = d["n91"]>0
    i,t = np.where(d["score"] & use[:,None])
    weight = d["score"]*(1.+(d["gap"]>=7))
    weight /= weight.sum(1,keepdims=True)
    z = d["z"]
    ctx = z[i,t,2][:,[1,2,4,5,8,11,14,17,18,19,21,24]]
    feats = []
    for start in range(0,len(raw),192):
        j = (i>=start)&(i<start+192)
        feats.append(neighbors(raw[start:start+192],i[j]-start,t[j]+30))
    f,m = [np.concatenate(v) for v in zip(*feats)]
    assert np.isfinite(f).all() and not m[:,12].any()
    np.testing.assert_array_equal(m.sum(1),np.rint(ctx[:,1]*24))
    data = dict(i=i,t=t,meta=d["meta"][i],y=d["truth"][i,t],length=d["length"][i],
                n31=d["n31"][i],gap=d["gap"][i,t],context=ctx,f=f,m=m,w=weight[i,t].astype("f"))
    for s in SEEDS:
        base = predict(restore("wide",s),torch.from_numpy(z).to(DEVICE))[i,t]
        data[str(s)] = base
    np.savez(path,**data)
    print(key,len(np.unique(i)),len(i),m.any(1).sum(),flush=True)
    return data


def tensor(data,seed):
    return [torch.as_tensor(data[k],device=DEVICE) for k in ("f","m","context",str(seed),"y","w")]


@torch.no_grad()
def apply(model,data):
    model.eval()
    out = []
    for j in range(0,len(data[0]),CFG["batch"]):
        guard()
        out.append(model(*(v[j:j+CFG["batch"]] for v in data[:4])).cpu().numpy())
    a = np.concatenate(out)
    assert np.isfinite(a).all()
    return a


def metric(dev,p):
    _,idx,inv = np.unique(dev["i"],return_inverse=True,return_index=True)
    inv = inv.reshape(-1)
    e = np.bincount(inv,weights=abs(p-dev["y"]))/np.bincount(inv)
    l = dev["length"][idx]
    r = {name:float(e[q].mean()) for name,q in
         [("long",l>=30),("donor",l==0),("short",(l>0)&(l<30))]}
    return dict(dev=float(np.mean(list(r.values()))),**r)


def restore_space(mode,s):
    net = Refine(mode)
    net.load_state_dict(torch.load(D/f"{mode}_{s}.pt",map_location="cpu",weights_only=True))
    return net.to(DEVICE).eval()


def train(mode,s,tr,dev):
    key = f"{mode}_{s}"
    done = D/f"{key}.json"
    if done.exists():
        return json.loads(done.read_text())
    torch.manual_seed(s)
    rng = np.random.default_rng(s)
    net = Refine(mode).to(DEVICE)
    trainset,val = tensor(tr,s),tensor(dev,s)
    ids = np.flatnonzero(tr["m"].any(1))
    opt = torch.optim.AdamW(net.parameters(),lr=CFG["lr"],weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=2,factor=.4)
    best,curve = np.inf,[]
    for epoch in range(1,CFG["epochs"]+1):
        net.train()
        loss_sum = 0.
        order = torch.as_tensor(rng.permutation(ids),device=DEVICE)
        for b in order.split(CFG["batch"]):
            guard()
            f,m,c,v,y,w = [x[b] for x in trainset]
            opt.zero_grad(set_to_none=True)
            pred = net(f,m,c,v)
            loss = (torch.nn.functional.smooth_l1_loss(pred,y,beta=.004,reduction="none")*w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.detach()*len(b)
        score = metric(dev,apply(net,val))
        row = dict(epoch=epoch,train=float(loss_sum/len(ids)),lr=opt.param_groups[0]["lr"],**score)
        curve.append(row)
        if score["dev"]<best:
            best,chosen = score["dev"],row
            torch.save(net.state_dict(),D/f"{key}.pt")
        scheduler.step(score["dev"])
        js(D/f"{key}_curve.json",curve)
        if epoch-chosen["epoch"]>=CFG["patience"]:
            break
    check = metric(dev,apply(restore_space(mode,s),val))
    assert abs(check["dev"]-best)<1e-7
    result = dict(seed=s,mode=mode,selected=chosen,stop=epoch)
    js(done,result)
    print(result,flush=True)
    return result


def run():
    configure_device(B2_MEMORY_FRACTION)
    D.mkdir(parents=True,exist_ok=True)
    if (D/"config.json").exists():
        assert json.loads((D/"config.json").read_text())==CFG
    js(D/"config.json",CFG)
    tr,dev = prepare("mix"),prepare("2018")
    assert len(np.unique(tr["i"]))==17768 and len(np.unique(dev["i"]))==3558
    results = []
    for mode in MODES:
        for s in SEEDS:
            js(D/"status.json",dict(state="training",model=mode,seed=s))
            results.append(train(mode,s,tr,dev))
    js(D/"frozen.json",results)
    js(D/"status.json",dict(state="frozen"))


if __name__=="__main__":
    run()
