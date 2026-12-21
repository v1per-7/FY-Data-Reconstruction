"""Prepare random calendar starts and natural donor masks for training only."""
from datetime import date,timedelta
import json
import h5py
import numpy as np
from fy3c_scale_data import D as OLD, RUN as SCALE, SHAPE, area, sample, balanced, ROOT, discover_files, orbit_composite

RUN=SCALE.parent/'run_20261214_strategy_v1'
D=RUN/'details'
C=RUN/'core_results'
SEED=20261214


def save(name,data):
    (D/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,
                                  default=lambda a:a.tolist()),encoding='utf8')


def draw(obs,meta,rng):
    n=len(obs)
    ids=np.full(n,-1)
    for _ in range(160):
        i=np.flatnonzero(ids<0)
        if not i.size:
            break
        b=rng.integers(0,n,len(i))
        hidden=(obs[i]&~obs[b]).sum(1)
        ok=(hidden>0)&(obs[i].sum(1)-hidden>=5)&(meta[i,2]!=meta[b,2])
        ok&=np.max(abs(meta[i,:2]-meta[b,:2]),1)>4
        ids[i[ok]]=b[ok]
    return ids


def prepare(year,files,train):
    rng=np.random.default_rng(SEED+year)
    # Read each day once. Offsets vary within the available calendar.
    jan=date(year,1,1)
    n=(date(year+1,1,1)-jan).days
    starts=np.sort(rng.choice(n-30,96,replace=False))
    buf=np.empty((31,*SHAPE),'f')
    annual=[]
    for day in range(n):
        path=files.get(jan+timedelta(days=day))
        if path:
            with h5py.File(path) as src:
                buf[day%31]=orbit_composite(src)
        else:
            buf[day%31]=np.nan
        start=day-30
        if start not in starts:
            continue
        w,m=sample(buf,train,360,rng,start)
        if len(w):
            annual.append((w[:,(start+np.arange(31))%31],m))
    x,m=(np.concatenate(t) for t in zip(*annual))
    obs=np.isfinite(x[:,:,12])
    donors=np.stack([draw(obs,m,rng) for _ in range(12)],1)
    ok=np.flatnonzero((donors>=0).all(1))
    q=np.array([((jan+timedelta(days=int(t)+15)).month-1)//3 for t in m[ok,2]])
    key=(q*24+m[ok,4])*3+np.digitize(m[ok,3],[13,22])
    target=ok[balanced(key,rng)[:5000]]
    assert len(target)==5000
    ds=donors[target]
    assert train[m[:,0],m[:,1]].all()
    np.savez_compressed(D/f'raw{year}.npz',x=x[target],meta=m[target],donors=ds,
                        donor_meta=m,valid=np.packbits(np.isfinite(x).reshape(len(x),-1),axis=1))
    print(year,len(target),len(np.unique(m[target,2])),flush=True)


def read(year):
    with np.load(D/f'raw{year}.npz') as f:
        valid=np.unpackbits(f['valid'],axis=1,count=775).reshape(-1,31,25).astype(bool)
        return f['x'],f['donors'],valid


if __name__=='__main__':
    for d in (D,C):
        d.mkdir(parents=True,exist_ok=True)
    files=discover_files(ROOT,set(range(2014,2018)))
    train,_=area()
    for year in range(2014,2018):
        if not (D/f'raw{year}.npz').exists():
            prepare(year,files,train)
    save('sampling.json',dict(seed=SEED,annual=5000,draws=12,days=31,
         stratification='year, midpoint quarter, grid zone and observed center days',
         masks='same year, different start, separated centers, at least 5 remaining observations'))
