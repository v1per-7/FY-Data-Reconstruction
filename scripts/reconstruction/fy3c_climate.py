"""Training-period seasonal backgrounds for frozen FY-3C masks. No target-year fitting."""
import json
import sys
from datetime import date

import numpy as np

from fy3c.calendar import archive, dates, read_calendar, years
from fy3c.io import csvout, js
from fy3c.metrics import interval
from fy3c.observations import composite
from fy3c.paths import EXPERIMENTS

S = EXPERIMENTS / "fy3c_support_v1" / "details"
OLD = EXPERIMENTS / "fy3c_december_v1" / "details"
D = EXPERIMENTS / "fy3c_climate_v1" / "details"
HISTORY = (2014, 2015, 2016, 2017)
WINDOWS = (7, 15, 30)
BASES = ["mean7", "mean15", "mean30", "harmonic"]
CFG = dict(history=HISTORY, dev=2018, test=2019, radii=WINDOWS,
           daily="mean of valid orbits, ignore unreadable dates and Feb 29",
           local="at least 3 valid days per year, at least two years, equal year weights",
           harmonic="annual + semiannual equal-year LS, >=2 years with >=30 days each, >=9 months, Gram condition <=100, clip [0,1]",
           primary="pick by 2018 equal mean MAE of long and donor no91 on common 4-method records",
           order="selected, mean15, mean30, harmonic. No fallback to single year.",
           blend="2018 choose CNN weight 0:.1:1 on no91 overlapping CNN and prior (equal long and donor MAE). Sole available estimate otherwise.",
           test_metric="paired block bootstrap 30x30, 2000 draws", seed=20261213)


def phase(d):
    return (date(2001, d.month, d.day) - date(2001, 1, 1)).days


def history(coords):
    """Gather just training dates and requested locations, no held-year values."""
    _, readable = read_calendar()
    raw = archive()
    h = np.full((len(coords), len(HISTORY), 365), np.nan, dtype="f")
    for j, yr in enumerate(HISTORY):
        for t in np.flatnonzero((years == yr) & readable):
            day = dates[t]
            if (day.month, day.day) == (2, 29):
                continue
            h[:, j, phase(day)] = composite(raw[t, coords[:,0], coords[:,1]])
    assert np.nanmin(h) >= 0 and np.nanmax(h) <= 1
    return h


def nearby(hist, loc, doy, radius):
    # Circular windows stay inside the allowed set of historical years.
    offsets = np.arange(-radius, radius+1)
    result = []
    for a in range(0, len(loc), 2048):
        sl = slice(a, a+2048)
        x = hist[loc[sl,None], :, (doy[sl,None]+offsets)%365].astype(float)
        n = np.isfinite(x).sum(axis=1)
        ok = n >= 3
        yr = np.nansum(x,axis=1)/n.clip(1)
        count = ok.sum(1)
        mu = (ok*yr).sum(1)/count.clip(1)
        std = np.sqrt((ok*(yr-mu[:,None])**2).sum(1)/(count-1).clip(1))
        mu[count<2] = np.nan
        std[count<2] = np.nan
        result.append((mu,count,std,(n*ok).sum(1)))
    return [np.concatenate(x) for x in zip(*result)]


def harmonics(hist, loc, doy):
    phi = 2*np.pi*np.arange(365)/365
    design = np.stack([np.ones(365),np.sin(phi),np.cos(phi),np.sin(2*phi),np.cos(2*phi)],1)
    valid = np.isfinite(hist)
    n = valid.sum(2)
    ok = n >= 30
    weights = valid * (ok/n.clip(1))[:,:,None]
    daily = weights.sum(1)
    months = np.array([date.fromordinal(date(2001,1,1).toordinal()+j).month for j in range(365)])
    support = sum((daily[:,months==m]>0).any(1) for m in range(1,13))
    gram = (daily @ (design[:,:,None]*design[:,None,:]).reshape(365,25)).reshape(-1,5,5)
    rhs = (np.nan_to_num(hist)*weights).sum(1) @ design
    use = (ok.sum(1)>=2) & (support>=9) & (np.linalg.cond(gram)<=100)
    coef = np.full((len(n),5),np.nan)
    coef[use] = np.linalg.solve(gram[use],rhs[use,:,None])[:,:,0]
    pred = (coef[loc]*design[doy]).sum(1)
    return pred.clip(0,1),ok.sum(1)[loc],support[loc],coef


def prepare(year):
    with np.load(S/f"{year}_data.npz") as f:
        i,t = np.where(f["score"])
        meta = f["meta"][i]
        idx = meta[:,2]+t-15
        assert (years[idx]==year).all() and year>max(HISTORY)
        assert not (f["x"][i,t+30,12]>=0).any()
        y = f["truth"][i,t].astype(float)
        d = dict(window=i, day=t, meta=meta, index=idx, truth=y, n91=f["n91"][i],
                 n31=f["n31"][i], length=f["length"][i], gap=f["gap"][i,t],
                 block=meta[:,0]//30*50+meta[:,1]//30)
    with np.load(S/f"mix{year}.npz") as f:
        d["kind"] = f["kind"][i]
        np.testing.assert_array_equal(d["truth"], f["truth"][i,t])
    coords,loc = np.unique(meta[:,:2], axis=0, return_inverse=True)
    loc = loc.reshape(-1)
    with np.load(S/"splits.npz") as sp:
        assert sp["held" if year==2019 else "train"][tuple(coords.T)].all()
        assert not sp["reserved"][tuple(coords.T)].any()
    doy = np.array([phase(dates[k]) for k in idx])
    print(year, len(i), len(coords),flush=True)
    h = history(coords)
    for radius in WINDOWS:
        for key,v in zip(("mean","years","sd","days"), nearby(h,loc,doy,radius)):
            d[key+str(radius)] = v
    d["harmonic"],d["harm_years"],d["harm_months"],coef = harmonics(h,loc,doy)
    np.savez_compressed(D/f"coefficients_{year}.npz",coords=coords,coef=coef)
    if year==2019:
        with np.load(OLD/"held_points.npz") as p:
            for k in ("window","day","meta","truth","n91","n31","length","gap","kind","block"):
                np.testing.assert_array_equal(p[k],d[k])
            for k in ("wide","no_residual","direct91","linear","same"):
                d[k] = p[k]
    else:
        import torch
        from fy3c_december import SEEDS, restore, predict
        torch.set_num_threads(2)
        raw = np.load(S/"2018_data.npz")["x"]
        x = composite(raw)
        z = np.concatenate([np.nan_to_num(x),np.isfinite(x),np.zeros_like(x[:,:,:1])],axis=2)
        assert z.shape==(len(raw),91,51)
        pred = np.mean([predict(restore("direct91",s),torch.from_numpy(z)) for s in SEEDS],0)
        pred[~np.isfinite(x).any((1,2))] = np.nan
        d["direct91"] = pred[i,t]
    np.savez_compressed(D/f"inputs_{year}.npz",**d)
    return d


def subsets(d):
    empty = d["n91"]==0
    return [(d["length"]>=30)&empty,(d["length"]==0)&empty]


def prior(d, preferred):
    out = np.full(len(d[preferred]),np.nan)
    source = np.full(len(out),"none",dtype="U12")
    for key in dict.fromkeys([preferred,"mean15","mean30","harmonic"]):
        use = ~np.isfinite(out) & np.isfinite(d[key])
        out[use],source[use] = d[key][use], key
    return out,source


def select(d):
    sets = subsets(d)
    y = d["truth"]
    def rank(values):
        common = np.isfinite(np.stack(list(values.values()))).all(0)
        counts = [int((q & common).sum()) for q in sets]
        assert min(counts)>0
        errors = {k:[float(abs(v[q & common]-y[q & common]).mean()) for q in sets] for k,v in values.items()}
        best = min(errors, key=lambda k:np.mean(errors[k]))
        return dict(counts=counts, long_donor_mae=errors, best=best)
    choice = rank({k:d[k] for k in BASES})
    v,_ = prior(d,choice["best"])
    blend = rank({str(j):v+(d["direct91"]-v)*j/10 for j in range(11)})
    return dict(method=choice,blend=blend,cnn_weight=int(blend["best"])/10)


if __name__ == "__main__" and sys.argv[1]=="dev":
    D.mkdir(exist_ok=True,parents=True)
    js(D/"config.json",CFG)
    js(D/"status.json",dict(state="dev"))
    dev = prepare(2018)
    policy = select(dev)
    js(D/"selection.json",policy)
    print(policy)
    js(D/"status.json",dict(state="frozen"))


def summary(d,sel,key,group,ref=None):
    a = d[key]
    j = sel & np.isfinite(a)
    if ref:
        j &= np.isfinite(d[ref])
    row = dict(group=group,method=key,ref=ref or "",total=int(sel.sum()),n=int(j.sum()))
    if not j.any():
        return row
    y = d["truth"][j]
    e = a[j]-y
    ids = np.column_stack((d["meta"][j,:2],d["index"][j]))
    _,u = np.unique(ids,axis=0,return_inverse=True)
    u = u.reshape(-1)
    row.update(blocks=len(np.unique(d["block"][j])),pixels=len(np.unique(ids[:,:2],axis=0)),
               unique=len(np.unique(u)),unique_mae=np.mean(np.bincount(u,weights=abs(e))/np.bincount(u)),
               mae=abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),
               ubRMSE=e.std(),p90=np.quantile(abs(e),.9))
    if ref:
        other = abs(d[ref][j]-y)
        diff = abs(e)-other
        lo,hi = interval(diff,d["block"][j])
        row.update(ref_mae=other.mean(),delta=diff.mean(),lo=lo,hi=hi)
    return row


def held():
    assert json.loads((D/"config.json").read_text()) == json.loads(json.dumps(CFG))
    policy = json.loads((D/"selection.json").read_text())
    with np.load(D/"inputs_2018.npz") as dev:
        assert policy==select(dev)
    d = prepare(2019)
    v,src = prior(d, policy["method"]["best"])
    c = d["direct91"].astype(float)
    both = np.isfinite(c)&np.isfinite(v)
    out = np.where(np.isfinite(v),v,c)
    out[both] = v[both]+policy["cnn_weight"]*(c[both]-v[both])
    empty = d["n91"]==0
    np.testing.assert_array_equal(~np.isfinite(d["wide"]),empty)
    d.update(prior=v,source=src,hybrid=out,
             v3_prior=np.where(empty,v,d["wide"]), v3_hybrid=np.where(empty,out,d["wide"]))
    np.testing.assert_array_equal(d["v3_prior"][~empty],d["wide"][~empty])
    np.savez_compressed(D/"held_points.npz",**d)
    rows = []
    for name,g,n in [("long",d["length"]>=30,688),("donor",d["length"]==0,7506)]:
        m = g & empty
        assert m.sum()==n
        for key in ("wide","v3_prior","v3_hybrid"):
            rows.append(summary(d,g,key,name))
        for key in [*BASES,"prior","direct91","hybrid"]:
            rows.append(summary(d,m,key,name+"_no91"))
        for k in [*BASES,"none"]:
            rows.append(summary(d,m&(src==k),"prior",name+"_via_"+k))
        for ref in ["wide","no_residual"]:
            rows.append(summary(d,g&~empty,"prior",name+"_supported",ref))
        rows.append(summary(d,m,"prior",name+"_paired","direct91"))
        rows.append(summary(d,m&~np.isfinite(c),"prior",name+"_cnn_empty"))
        rows.append(summary(d,m&~np.isfinite(v),"direct91",name+"_prior_empty"))
        common = m & np.isfinite(np.stack([d[b] for b in BASES])).all(0)
        for k in BASES:
            rows.append(summary(d,common,k,name+"_common"))
        for j in (2,3,4):
            rows.append(summary(d,m&(src=="mean7")&(d["years7"]==j),"prior",name+"_years"+str(j)))
        for left,right in [(0,.02),(.02,.05),(.05,2)]:
            rows.append(summary(d,m&(src=="mean7")&(d["sd7"]>=left)&(d["sd7"]<right),"prior",name+"_sd7_"+str(left)))
        for k in ("prior","v3_prior"):
            row = next(r for r in rows if r["group"]==name+("_no91" if k=="prior" else "") and r["method"]==k)
            print(row)
    csvout(D/"scores.csv",rows)
    for row in rows:
        if row["group"].endswith(("_paired","_cnn_empty","_supported","_prior_empty","_common","_via_mean7","_via_mean15","_via_mean30","_via_harmonic")):
            print(row["group"],row["method"],row["n"],*[round(float(row[k]),6) for k in ("mae","ref_mae","lo","hi") if k in row])
    js(D/"status.json",dict(state="scored",rows=len(d["truth"]),history=HISTORY))


if __name__=="__main__" and sys.argv[1]=="held":
    held()


def audit():
    """Check source values independently and quantify within-window changes."""
    raw = archive()
    _,readable = read_calendar()
    rows = []
    rng = np.random.default_rng(CFG["seed"])
    with np.load(D/"held_points.npz") as f:
        p = dict(f)
    y = p["truth"]
    rr,cc = p["meta"][:,:2].T
    np.testing.assert_allclose(composite(raw[p["index"],rr,cc]),y,atol=1e-7)
    for j in rng.choice(len(y),64,replace=False):
        monthday = dates[p["index"][j]]
        v = []
        for k in HISTORY:
            center = date(k,monthday.month,monthday.day)
            nearby_dates = [i for i in np.flatnonzero((years==k)&readable)
                            if abs((dates[i]-center).days)<=7 and
                            not (dates[i].month==2 and dates[i].day==29)]
            if monthday.month in (2,3) and k==2016:
                nearby_dates = [i for i in np.flatnonzero((years==k)&readable)
                                if (dates[i].month,dates[i].day)!=(2,29) and
                                abs(phase(dates[i])-phase(monthday))<=7]
            daily = [a[a>=0].mean()/1000 for a in raw[nearby_dates,rr[j],cc[j]] if (a>=0).any()]
            if len(daily)>=3:
                v.append(np.mean(daily))
        assert p["years7"][j]==len(v)
        np.testing.assert_allclose(np.mean(v) if len(v)>=2 else np.nan,p["mean7"][j],atol=1e-7)
    for group,sel in zip(("long","donor"),subsets(p)):
        supported = sel & np.isfinite(p["prior"])
        assert np.isfinite(p["v3_hybrid"][sel]).all()
        for group2,mask in [("all",supported),("paired",supported & np.isfinite(p["direct91"]))]:
            for key in (["prior"] if group2=="all" else ["prior","direct91"]):
                sigmas,truth_std,maes,zero,co = [],[],[],[],[]
                for w in np.unique(p["window"][mask]):
                    idx = mask & (p["window"]==w)
                    if idx.sum()<3 or y[idx].std()<1e-8:
                        continue
                    a = p[key][idx]; b = y[idx]
                    sigmas.append(a.std())
                    truth_std.append(b.std())
                    aa,bb = a-a.mean(),b-b.mean()
                    maes.append(np.mean(abs(aa-bb)))
                    zero.append(np.mean(abs(bb)))
                    if a.std()>1e-8:
                        co.append(np.corrcoef(a,b)[0,1])
                rows.append(dict(scene=group,subset=group2,model=key,windows=len(sigmas),
                                 avg_pred_sd=np.mean(sigmas),avg_true_sd=np.mean(truth_std),
                                 centered_mae=np.mean(maes),constant_centered_mae=np.mean(zero),
                                 R_windows=len(co),median_within_R=np.median(co)))
    csvout(D/"dynamics.csv",rows)
    js(D/"checks.json",dict(target_days_checked=len(y),prior_samples_checked=64,
                            mean7_matched=True,original_predictions_unchanged=True))
    print(rows)


if __name__=="__main__" and sys.argv[1]=="audit":
    audit()
