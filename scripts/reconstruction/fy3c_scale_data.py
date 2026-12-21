"""Stratified native-grid windows and paired natural masks for the scaling study."""
import json
from pathlib import Path
from datetime import date,timedelta
import h5py
import numpy as np
from fy3c_long_gap import old, RUN as PRIOR, bounds
from prepare_fy3c_benchmark_diagnostics import discover_files
from run_fy3c_spatiotemporal_pilot import orbit_composite
from fy3c_benchmark_protocol import masked

RUN=PRIOR.parent/'run_20261213_scale_v1'
D=RUN/'details'
C=RUN/'core_results'
ROOT=Path(r'D:\风云数据\FY-3C_VSM')
SEED=20261214
SHAPE=(586,1383)


def save(name,obj):
    (D/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist(),allow_nan=False),encoding='utf8')


def area():
    with old('fixed_protocol') as f:
        blocks=f['held_blocks'].astype(int)
        coords=f['coords'].astype(int)
        tr=coords[f['train_ids']]
    train=np.ones(SHAPE,bool)
    hold=np.zeros(SHAPE,bool)
    for r,c in blocks*30:
        train[max(0,r-4):r+34,max(0,c-4):c+34]=False
        hold[r+4:r+26,c+4:c+26]=True
    for r,c in tr:
        hold[max(0,r-4):r+5,max(0,c-4):c+5]=False
    for a in [train,hold]:
        a[:2]=a[-2:]=False
        a[:,:2]=a[:,-2:]=False
    return train,hold


def cube(files,start):
    x=np.full((31,*SHAPE),np.nan,'f')
    for t in range(31):
        path=files.get(start+timedelta(days=t))
        if path:
            with h5py.File(path) as f:
                x[t]=orbit_composite(f)
    return x


def balanced(keys,rng):
    order=rng.permutation(len(keys))
    s=order[np.argsort(keys[order],kind='stable')]
    rank=np.arange(len(s))
    depth=rank-np.maximum.accumulate(np.where(np.r_[True,np.diff(keys[s])!=0],rank,0))
    return s[np.argsort(depth+rng.random(len(s)))]


def region(r,c):
    return (r//147)*6+c//231


def sample(x,allowed,n,rng,stamp):
    count=np.isfinite(x).sum(0)
    r,c=np.where(allowed&(count>=6))
    key=region(r,c)*3+np.digitize(count[r,c],[13,22])
    k=balanced(key,rng)[:n]
    r,c=r[k],c[k]
    dr,dc=np.indices((5,5)).reshape(2,-1)-2
    windows=x[:,r[:,None]+dr,c[:,None]+dc].transpose(1,0,2)
    meta=np.column_stack((r,c,np.full(len(r),stamp),count[r,c],region(r,c)))
    return windows,meta


def match(w,m,n,rng):
    # Separate supply of masks, all from the same year and split.
    obs=np.isfinite(w[:,:,12])
    pick=np.full(len(w),-1)
    for _ in range(120):
        a=np.flatnonzero(pick<0)
        if not len(a):
            break
        b=rng.integers(len(w),size=len(a))
        hidden=(obs[a]&~obs[b]).sum(1)
        good=(hidden>=1)&(obs[a].sum(1)-hidden>=5)&(m[a,2]!=m[b,2])&(
            np.max(abs(m[a,:2]-m[b,:2]),1)>4)
        pick[a[good]]=b[good]
    ids=np.flatnonzero(pick>=0)
    season=(m[ids,2]%100-1)//3
    keys=(season*24+m[ids,4])*3+np.digitize(m[ids,3],[13,22])
    ids=ids[balanced(keys,rng)[:n]]
    assert len(ids)==n,(n,len(ids))
    donor=pick[ids]
    visible,score=masked(w[ids],~np.isfinite(w[donor]))
    assert (score.sum(1)>0).all() and (np.isfinite(visible[:,:,12]).sum(1)>=5).all()
    return dict(x=visible,score=score,truth=w[ids,:,12],meta=m[ids],donor=m[donor])


def build():
    for folder in (D,C):
        folder.mkdir(parents=True,exist_ok=True)
    train,hold=area()
    files=discover_files(ROOT,set(range(2014,2019)))
    sizes={}
    for year in range(2014,2019):
        path=D/f'sample{year}.npz'
        if path.exists():
            continue
        rng=np.random.default_rng(SEED+year)
        annual=[]
        for month in range(1,13):
            start=min(date(year,month,1),date(year,12,1))
            x=cube(files,start)
            w,m=sample(x,hold if year==2018 else train,1000 if year==2018 else 2400,rng,year*100+month)
            annual.append((w,m))
        w,m=(np.concatenate(q) for q in zip(*annual))
        print(year,len(w),'candidates',flush=True)
        data=match(w,m,4000 if year==2018 else 12500,rng)
        np.savez_compressed(path,**data)
        sizes[year]=len(data['meta'])
        print('ready',year,flush=True)
    save('sampling.json',dict(seed=SEED,files=len(files),years=list(range(2014,2019)),
        regions='4 by 6 grid bands',seasons='Jan-Mar Apr-Jun Jul-Sep Oct-Dec',
        visible_days_before_mask=['6-12','13-21','22-31'],held_blocks='previous 30x30 blocks inset by four cells',
        train_denied='each held block plus four cells',length=31,start='first day of month',
        sizes=sizes))


if __name__=='__main__':
    build()
