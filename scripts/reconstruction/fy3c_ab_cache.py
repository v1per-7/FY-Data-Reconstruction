from fy3c_ab_base import *
import h5py
from collections import Counter
def build():
    cache=np.lib.format.open_memmap(A/'raw.npy','w+',dtype='i2',shape=(len(dates),*shape,2))
    groups={}
    for t,row in enumerate(listing):
        if not avail[t]:
            cache[t]=-1
            continue
        with h5py.File(row['path']) as f:
            corners=[float(np.ravel(f.attrs[key])[0]) for key in ['Left-Top X','Left-Top Y','Right-Bottom X','Right-Bottom Y']]
            assert np.allclose(corners,[-179.8698,85.3123,179.8698,-85.3123],atol=.0002)
            key=str([float(np.ravel(f.attrs[k])[0]) for k in ('Standard Projection Latitude1','Standard Projection Latitude2')])
            groups.setdefault(key,[]).append(row['date'])
            for i,name in enumerate(['VSM_A','VSM_D']):
                ds=f[name]
                assert np.isclose(ds.attrs['Slope'],.001).all() and (ds.attrs['Intercept']==0).all()
                v=ds[:]
                lo,hi=ds.attrs['valid_range']
                assert lo==0 and hi==1000
                cache[t,:,:,i]=np.where((v>=lo)&(v<=hi)&(v!=ds.attrs['FillValue']),v,-1)
        if t%300==0:
            cache.flush()
            print(t,flush=True)
    cache.flush()
    js(A/'projection_dates.json',groups)
    print({k:(len(a),a[0],a[-1]) for k,a in groups.items()})
if __name__=='__main__':
    build()
