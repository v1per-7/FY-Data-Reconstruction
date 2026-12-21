"""Stage 1. Fixed-mask evaluation and training-only calibration of temporal transfer."""
import csv
import json
from pathlib import Path
import numpy as np
from fy3c_benchmark_protocol import OUTPUT, REFERENCE, PATCHES, masked, SCENES
from evaluate_fy3c_anomaly_baseline import anomaly_baseline
from prepare_fy3c_benchmark_diagnostics import transplant_masks

OLD = OUTPUT / 'details'
RUN = OUTPUT.parents[1] / 'fy3c_long_gap/run_20261213_v1'
D, CORE = RUN / 'details', RUN / 'core_results'
S = 'mask_transplant'
SEED = 20261213
CFG = json.loads((OUTPUT/'config.json').read_text(encoding='utf8'))
TAUS = (0, 1, 2, 4, 8, 16)


def save(name, obj):
    (D/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                   default=lambda a: a.tolist(), allow_nan=False), encoding='utf8')


def table(name, rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def old(name):
    return np.load(OLD/(name+'_2018.npz'))


def interval(delta, pixels):
    _, k = np.unique(pixels,return_inverse=True)
    n, e = np.bincount(k), np.bincount(k,weights=delta)
    j = np.random.default_rng(SEED).integers(len(n),size=(2000,len(n)))
    return np.quantile(e[j].sum(1)/n[j].sum(1),[.025,.975])


def bounds(visible):
    v = np.isfinite(visible[:,:,12])
    t = np.arange(31)
    left = np.maximum.accumulate(np.where(v,t,-1),axis=1)
    right = np.minimum.accumulate(np.where(v,t,31)[:,::-1],axis=1)[:,::-1]
    return left,right


def prepare(year, scene=S):
    with np.load(REFERENCE) as ref, np.load(PATCHES) as patches, old('fixed_protocol') as fixed:
        x = patches[f'patch_{year}']
        pix, start = ref[f'pixels_{year}'],ref[f'starts_{year}']
        rows = np.flatnonzero(np.isin(pix,fixed['train_ids']))
        if year == 2018:
            with old('mask_transplant') as m:
                if scene == S:
                    rows,remove,idx = m['target_rows'],m['remove'],m['score_index']
                    np.testing.assert_array_equal(remove,~np.isfinite(x[m['donor_rows']]))
                else:
                    rows,remove,idx = fixed['validation_rows'],fixed[scene+'_remove'],fixed[scene+'_score_index']
        else:
            rows,_,remove,_ = transplant_masks(x,rows,pix,start)
        visible, score = masked(x[rows],remove)
        i,t = np.where(score)
        index = np.column_stack((rows[i],pix[rows[i]],start[rows[i]]+t))
        if year==2018:
            np.testing.assert_array_equal(index,idx)
        truth = x[rows,:,12][score]
        linear,anomaly,count,usable = anomaly_baseline(visible,CFG['mean'])
        left,right = bounds(visible)
        a,b = left[score],right[score]
        days = np.arange(31)
        inside = (days>a[:,None]) & (days<b[:,None])
        d = abs(t[:,None]-days)
        same = (usable[i]>0) & inside & (d>0)
        dist = np.where(same,d,99)
        nearest = dist.min(1)
        # Both equally near dates receive the same weight.
        donors = same & (dist==nearest[:,None])
        signal = (anomaly[i]*donors).sum(1)/np.maximum(1,donors.sum(1))
        support = ((count[i]>0)&inside).any(1)
        z = dict(visible=visible,score=score,i=i,t=t,y=truth.astype(float),idx=index,
                 date=ref['dates'][index[:,2]].astype('datetime64[D]').astype(str),
                 lin=linear[score],an=anomaly[score],seen=count[score],u=usable[score],
                 base=linear[score].astype(float)+anomaly[score],a=a,b=b,g=b-a-1,
                 signal=signal,dist=nearest,support=support)
        if year==2018:
            with old('anomaly_baseline') as saved:
                for key,field in [('truth','y'),('linear','lin'),('mean_anomaly','an'),
                                  ('visible_neighbor_count','seen'),('usable_neighbor_count','u')]:
                    np.testing.assert_allclose(saved[scene+'_'+key],z[field],atol=1e-7,rtol=0)
        return z


def load(key):
    with np.load(D/f'{key}.npz') as f:
        return dict(f)


def transfer(z,tau):
    if not tau:
        return z['base']
    return z['base'] + np.where(z['seen']==0,z['signal']*np.exp(-z['dist']/tau),0.)


def groups(z):
    g,h = z['g'],z['seen']>0
    long = g>=7
    sides = {'both':(z['a']>=0)&(z['b']<31),'past':(z['a']>=0)&(z['b']==31),
             'future':(z['a']==-1)&(z['b']<31)}
    yield from [('all',g>0),('long',long),('14+',g>=14),('long_seen',long&h),
                ('long_none',long&~h),('long_other_day',long&~h&(z['dist']<99)),
                ('long_empty',long&~z['support'])]
    for side,j in dict(sides,one=~sides['both']).items():
        for label,k in [('seen',h),('none',~h)]:
            yield 'long_'+side+'_'+label,long&j&k
    for label,k in [('1-3',g<=3),('4-6',(g>3)&(g<=6)),('7-13',(g>=7)&(g<14)),('14plus',g>=14)]:
        for side,j in sides.items():
            for key,m in [('seen',h),('none',~h)]:
                yield label+'_'+side+'_'+key,k&j&m
    near = np.minimum(np.where(z['a']>=0,z['t']-z['a'],99),
                      np.where(z['b']<31,z['b']-z['t'],99))
    for lo,hi in [(1,1),(2,3),(4,6),(7,31)]:
        yield f'long_anchor_{lo}_{hi}',long&(near>=lo)&(near<=hi)


def compare(z, preds, focus=False):
    rows=[]
    for name,j in groups(z):
        if not j.any() or (focus and name not in ('all','long','14+','long_seen','long_none','long_empty')):
            continue
        pix=z['idx'][j,1]
        ref=abs(z['base'][j]-z['y'][j])
        rec=dict(group=name,n=j.sum(),pixels=len(np.unique(pix)),
                 segments=len(np.unique(np.c_[z['i'][j],z['a'][j]],axis=0)),
                 base=ref.mean(),qualified=(z['u'][j]>0).sum())
        for key,p in preds.items():
            assert np.isfinite(p).all()
            e=abs(p[j]-z['y'][j])
            rec[key]=e.mean()
            if name in ('all','long','14+','long_seen','long_none','long_other_day','long_empty'):
                rec[key+'_lo'],rec[key+'_hi']=interval(e-ref,pix)
            else:
                rec[key+'_lo']=rec[key+'_hi']=''
        rows.append(rec)
    return rows


def tests():
    x=np.full((4,31,25),np.nan,dtype='f')
    x[0,[0,9],12]=[.1,.19]
    x[1,9,12]=.2
    x[2,0,12]=.3
    x[0,[0,4],1]=.2
    l,r=bounds(x)
    assert (r-l-1)[:,4].tolist()==[8,9,30,31]
    lin,an,_,u=anomaly_baseline(x,.21)
    np.testing.assert_allclose(lin[:,4],[.14,.2,.3,.21],atol=1e-6)
    assert not u[0,4] and not an[0,4]
    mask=np.zeros_like(x,bool)
    mask[:,4,12]=True
    for val in (.01,.99):
        x[:,4,12]=val
        v,_=masked(x,mask)
        np.testing.assert_array_equal(anomaly_baseline(v,.21)[0],lin)


def temporal():
    with np.load(REFERENCE) as ref, old('fixed_protocol') as fixed:
        dates=ref['dates'].astype('datetime64[D]')
        year=dates.astype('datetime64[Y]').astype(int)+1970
        x=ref['series'][:,fixed['train_ids']]
        rows=[]
        for lag in (1,3,7,14,21,30):
            j=(year[:-lag]>=2014)&(year[lag:]<=2017)&((dates[lag:]-dates[:-lag]).astype(int)==lag)
            dif=abs(x[lag:][j]-x[:-lag][j])
            sub=dif[:,np.isfinite(dif).sum(0)>=10]
            rows.append(dict(days=lag,pairs=np.isfinite(sub).sum(),pixels=sub.shape[1],
                             median=np.median(np.nanmedian(sub,0)),p90=np.median(np.nanquantile(sub,.9,axis=0))))
        table('time.csv',rows)
        print(rows)


def run():
    for path in (D,CORE):
        path.mkdir(parents=True,exist_ok=True)
    tests()
    temporal()
    scores=[]
    for year in range(2014,2019):
        z=prepare(year)
        np.savez_compressed(D/f'{year}.npz',**z)
        if year<2018:
            j=(z['g']>=7)&(z['seen']==0)
            scores.append([abs(transfer(z,t)[j]-z['y'][j]).sum() for t in TAUS])
    tau=TAUS[np.argmin(np.sum(scores,axis=0))]
    save('transfer.json',dict(grid=TAUS,absolute_sums=scores,years=[2014,2015,2016,2017],tau=tau))
    with old('anomaly_radius') as radius, old('checkpoint_fp32') as cnn:
        np.testing.assert_array_equal(radius['score_index'],z['idx'])
        np.testing.assert_array_equal(cnn[S+'_score_index'],z['idx'])
        preds=dict(linear=z['lin'],cnn=cnn['cnn_'+S],other_day=transfer(z,tau),
                   far=np.where(z['u']==0,radius['5_prediction'],z['base']))
    assert len(z['y'])==9714 and sum(z['g']>=7)==2362
    rows=compare(z,preds)
    np.testing.assert_allclose([rows[0][k] for k in ('linear','base','cnn')],[.01818,.01543,.01949],atol=5.1e-6)
    table('information.csv',rows)
    print('tau',tau)
    for row in rows[:7]:
        print(row)
    save('stage1.json',dict(seed=SEED,draws=2000,tests='passed',status='complete'))
    for scene in ('patch_gap7','patch_gap14','center_gap14'):
        np.savez_compressed(D/f'{scene}.npz',**prepare(2018,scene))


if __name__=='__main__':
    run()
