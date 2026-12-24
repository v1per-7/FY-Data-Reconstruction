"""Stratified native-grid windows and paired natural masks for the scaling study."""
from fy3c.io import js
from datetime import date,timedelta
import h5py
import numpy as np
from fy3c.sampling import SHAPE, area, balanced, sample, draw_donors, MIN_VISIBLE
from fy3c.observations import orbit_composite
from fy3c.paths import SCALE_RUN as RUN, FY_SOURCE as ROOT
from prepare_fy3c_benchmark_diagnostics import discover_files
from fy3c_benchmark_protocol import masked

D=RUN/'details'
C=RUN/'core_results'
SEED=20261214


def save(name,obj):
    js(D/name,obj)


def cube(files,start):
    x=np.full((31,*SHAPE),np.nan,'f')
    for t in range(31):
        path=files.get(start+timedelta(days=t))
        if path:
            with h5py.File(path) as f:
                x[t]=orbit_composite(f)
    return x


def match(w,m,n,rng):
    # Separate supply of masks, all from the same year and split.
    obs=np.isfinite(w[:,:,12])
    pick=draw_donors(obs,m,rng,attempts=120)
    ids=np.flatnonzero(pick>=0)
    season=(m[ids,2]%100-1)//3
    keys=(season*24+m[ids,4])*3+np.digitize(m[ids,3],[13,22])
    ids=ids[balanced(keys,rng)[:n]]
    assert len(ids)==n,(n,len(ids))
    donor=pick[ids]
    visible,score=masked(w[ids],~np.isfinite(w[donor]))
    assert (score.sum(1)>0).all() and (np.isfinite(visible[:,:,12]).sum(1)>=MIN_VISIBLE).all()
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
