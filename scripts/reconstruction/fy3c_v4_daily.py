"""Retrospective V4 inference on natural gaps. No refitting or feedback of predictions."""
import json
from datetime import date
import h5py
import numpy as np
import torch
from fy3c.calendar import dates, archive, read_calendar
from fy3c.observations import composite
from fy3c.paths import EXPERIMENTS
from fy3c.models.spatial_extra import neighbors
from fy3c.models.adaptive import AdaptiveIF
from fy3c.models.residual import ResidualModel
from fy3c.models.spatial_fusion import KEEP, independent_features
from fy3c_ablate_export import D as COMPACT, load_compact
import fy3c_climate as climate
import fy3c_trust as trust

OUT = EXPERIMENTS / "fy3c_v4_daily_2019" / "details"
MASK = EXPERIMENTS / "fy3c_MODIS_20261215" / "FY3C_MODIS_2014-2019.nc"
DAYS = [date(2019,m,15) for m in (2,4,8,11)]
POLICY = json.loads((trust.D/"frozen.json").read_text())
assert POLICY["selected"] == "pred"


def histories(coords):
    """Stream historical data once and evaluate the original climate model in small blocks."""
    h = climate.history(coords)
    ds = []
    for day in DAYS:
        if (OUT/f"prior_{day}.npz").exists():
            continue
        ds.append((day,climate.phase(day),{}))
    for j in range(0,len(h),1024):
        b = h[j:j+1024]
        loc = np.arange(len(b))
        if not ds:
            return
        locs = np.tile(loc,len(ds))
        doy = np.repeat([d for _,d,_ in ds],len(loc))
        harmonic,_,months,_ = climate.harmonics(b,locs,doy)
        for k,(day,phase,d) in enumerate(ds):
            sl = slice(k*len(loc),(k+1)*len(loc))
            for r in climate.WINDOWS:
                for name,v in zip(("mean","years","sd","days"),climate.nearby(b,loc,doy[sl],r)):
                    d.setdefault(name+str(r),[]).append(v)
            d.setdefault("harmonic",[]).append(harmonic[sl])
            d.setdefault("harm_months",[]).append(months[sl])
    for day,_,d in ds:
        np.savez_compressed(OUT/f"prior_{day}.npz",**{k:np.concatenate(v) for k,v in d.items()})


def estimates(raw,t,layers,models):
    """Score only each target date. t is relative to the central 31-day output."""
    rows = np.arange(len(raw))
    z = np.zeros((len(raw),3,45),"f")
    z[...,KEEP] = independent_features(raw)[rows,t]
    x = torch.as_tensor(raw)
    for j,n in enumerate((31,61,91)):
        scorer = layers[n]
        _,_,ok,c,_ = ResidualModel._observations(scorer,x)
        borrow = ResidualModel._neighbors(scorer,ok,c)[2]
        val = (borrow[rows,t+(n-31)//2]*.14+.21).numpy()
        a = z[:,j]
        a[:,38] = np.where(a[:,2]>0,val,a[:,32])
        a[:,31] = ((a[:,38]-a[:,39])/.05).clip(-5,5)
    f,m = neighbors(raw,rows,t+30)
    ctx = z[:,2][:,[1,2,4,5,8,11,14,17,18,19,21,24]]
    np.testing.assert_array_equal(m.sum(1),np.rint(ctx[:,1]*24))
    data = [torch.from_numpy(v) for v in (f,m,ctx)]
    baselines,weights,sp = [],[],[]
    for net,att in models:
        b,w,_,_ = AdaptiveIF.forward(net,torch.from_numpy(z[:,None]),diagnose=True,disable_if=True)
        baselines.append(b[:,0].numpy())
        weights.append(w[:,0].numpy())
        sp.append(att(*data,b[:,0]).numpy())
    return ctx,m.sum(1),np.mean(weights,0),np.array(baselines).T,np.array(sp).T,z[:,2,32]


def fuse(d,pieces):
    """Mirror the frozen V4 source features and call the original gate and interval heads."""
    clim,source = climate.prior(d,"mean7")
    mask = d["n91"]>0
    n = len(mask)
    weight,context,agreement = np.zeros((n,3)),np.zeros((n,12)),np.zeros((n,2))
    linear,combination = np.full(n,np.nan),np.full(n,np.nan)
    count = np.zeros(n,int)
    if mask.any():
        ctx,num,w,b,sp,lin = (np.concatenate(v) for v in zip(*pieces))
        context[mask],count[mask],weight[mask],linear[mask] = ctx,num,w,lin
        combination[mask] = sp.mean(1)
        agreement[mask,0] = sp.std(1)/.01
        agreement[mask,1] = abs(combination[mask]-b.mean(1))/.01
    values = np.column_stack((linear,combination,clim))
    available = np.isfinite(values)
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
    result = dict(x=np.nan_to_num(features).clip(-6,6).astype("f"),values=values,
                  valid=available,base=np.where(mask,combination,clim),
                  group=np.where(~mask,0,np.where(count>0,2,1)),neighbors=count,source=source)
    trust.predict(result,"gate")
    trust.predict(result,"scale")
    result["radius"] = result["scale"]*np.asarray(POLICY["q"])[result["group"]]
    return result


def verify(layers,models):
    ref = dict(np.load(trust.D/"held_points.npz"))
    idx = np.random.default_rng(42).choice(len(ref["pred"]),600,replace=False)
    d = {k:v[idx] for k,v in np.load(climate.D/"held_points.npz").items()}
    supported = d["n91"]>0
    raw = np.load(climate.S/"2019_data.npz")["x"][d["window"][supported]]
    t = d["day"][supported]
    pieces = [estimates(raw[j:j+128],t[j:j+128],layers,models) for j in range(0,len(t),128)]
    pred = fuse(d,pieces)
    for k in ("pred","radius","neighbors","weights"):
        np.testing.assert_allclose(pred[k],ref[k][idx],atol=2e-6,rtol=1e-5)
    print("V4 replay 600 targets, max error",np.nanmax(abs(pred["pred"]-ref["pred"][idx])),flush=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    layers = load_compact(COMPACT/"compact.pt")[0]
    models = [(trust.restore("wide",s),trust.restore_space("attention",s)) for s in trust.SEEDS]
    verify(layers,models)
    a = archive()
    with h5py.File(MASK) as f:
        study = f["study"][:]==1
    assert study.sum()==208514
    coords = np.argwhere(study)
    _,readable = read_calendar()
    if any(not (OUT/f"prior_{day}.npz").exists() for day in DAYS):
        print("2014-17 seasonal features",flush=True)
        histories(coords)
    for day in DAYS:
        dest = OUT/f"day_{day}.npz"
        if dest.exists():
            continue
        i = dates.index(day)
        assert readable[i-45:i+46].all()
        block = np.pad(a[i-45:i+46],((0,0),(2,2),(2,2),(0,0)),constant_values=-999)
        obs = composite(a[i][study])
        missing = ~np.isfinite(obs)
        center = block[:,coords[missing,0]+2,coords[missing,1]+2]
        avail = (center>=0).any(2)
        d = {k:v[missing] for k,v in np.load(OUT/f"prior_{day}.npz").items()}
        d.update(n91=avail.sum(0),n31=avail[30:61].sum(0))
        targets = coords[missing][d["n91"]>0]
        offsets = np.arange(25)
        pieces = []
        for j in range(0,len(targets),128):
            y,x = targets[j:j+128].T
            raw = block[:,y[:,None]+offsets//5,x[:,None]+offsets%5].transpose(1,0,2,3).copy()
            assert (raw[:,45,12]<0).all()
            pieces.append(estimates(raw,np.full(len(y),15),layers,models))
            if j%12800==0:
                print(day,j,len(targets),flush=True)
        r = fuse(d,pieces)
        p = r["pred"]
        keep = (p>=0)&(p<=1)
        flag = np.ones(len(obs),np.uint8)
        flag[missing] = np.where(keep,np.where(d["n91"]>0,2,3),np.where(np.isfinite(p),5,4))
        full = obs.copy()
        full[missing] = np.where(keep,p,np.nan)
        np.testing.assert_array_equal(obs[~missing],full[~missing])
        np.savez_compressed(dest,obs=obs,full=full,flag=flag,raw_prediction=p,
                            n91=d["n91"],neighbors=r["neighbors"],weights=r["weights"],
                            radius=r["radius"],source=r["source"])
        print(day,np.bincount(flag,minlength=6),flush=True)

if __name__=="__main__":
    main()
