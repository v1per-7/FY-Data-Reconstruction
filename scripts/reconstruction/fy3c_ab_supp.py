from fy3c_ab_base import *
from scipy.ndimage import distance_transform_cdt

def run():
    land=dict(np.load(A/'land.npz'))
    dom=land['domain']
    area=land['area']*land['fraction']
    s=dict(np.load(A/'stats.npz'))
    z=dict(np.load(A/'zones.npz'))
    src=archive()
    # independent recount from chronological archive including truncated lengths
    cuts=np.flatnonzero(np.diff(np.r_[False,avail,False]))
    n=dom.sum()
    hist=np.zeros((3,2200),dtype='i8')
    trunc=hist.copy()
    longdays=np.zeros((3,3,n),'u2')
    p50,p90,mu=[np.zeros(shape,'f') for i in range(3)]
    rawf=np.flatnonzero(dom)
    act=src.reshape(len(dates),-1,2)
    for start in range(0,len(rawf),2500):
        ix=rawf[start:start+2500]
        batch=act[:,ix]
        for k in range(3):
            valid=(batch[:,:,k]>=0 if k<2 else (batch>=0).any(2))
            comp=[]
            for a,b in cuts.reshape(-1,2):
                m=~valid[a:b].T
                edges=np.diff(np.pad(m.astype('i1'),((0,0),(1,1))),axis=1)
                ids,l=np.where(edges==1)
                end=np.where(edges==-1)[1]
                g=end-l
                whole=(l>0)&(end<b-a)
                hist[k]+=np.bincount(g[whole],minlength=2200)
                trunc[k]+=np.bincount(g[~whole],minlength=2200)
                for j,days in enumerate([7,14,30]):
                    longdays[k,j,start:start+len(ix)]+=np.bincount(ids,weights=np.where(g>=days,g,0),minlength=len(ix)).astype('u2')
                if k==2:
                    comp.append((ids[whole],g[whole]))
            if k==2:
                ids,g=(np.concatenate(v) for v in zip(*comp))
                counts=np.bincount(ids,minlength=len(ix))
                order=np.lexsort((g,ids))
                ok=counts>0
                for field,quantile in [(p50,.5),(p90,.9)]:
                    step=(counts.cumsum()-counts+np.ceil(counts*quantile).astype(int)-1)[ok]
                    field.ravel()[ix[ok]]=g[order[step]]
                mu.ravel()[ix[ok]]=np.bincount(ids,weights=g,minlength=len(ix))[ok]/counts[ok]
    lengths=np.arange(2200)
    for k in range(3):
        assert hist[k]@lengths==s['gapdays'][k,:,dom].sum()
        assert trunc[k]@lengths==s['truncated'][k,dom].sum()
    rows=[]
    for d in (7,14,30,90,180):
        row=dict(days=d)
        for k,key in enumerate(['A','D','union']):
            row[key+'_complete_days']=hist[k,d:]@lengths[d:]
            row[key+'_incl_cut_lower_bound']=(hist[k,d:]+trunc[k,d:])@lengths[d:]
        rows.append(row)
    csvout(A/'long_thresholds.csv',rows)
    np.savez_compressed(A/'duration.npz',p50=p50,p90=p90,mean=mu,hist=hist,truncated=trunc,observed_long=longdays)
    print(rows,flush=True)
    # Area, threshold and seasonal robustness checks
    rows=[]
    cnt=s['Y'][:,2].sum(0)
    for t in [.3,.5,.7]:
        m=(land['ice']<.5)&(land['fraction']>=t)
        rows.append(dict(threshold=t,pixels=m.sum(),never=(m&(cnt==0)).sum(),area=area[m].sum(),
                         obs=np.average(cnt[m]/avail.sum(),weights=area[m])))
    csvout(A/'sensitivity.csv',rows)
    yearsup=np.array([sum(avail&(years==y)) for y in range(2014,2020)])
    classes=np.digitize(s['Y'][:,2]/yearsup[:,None,None],[.05,.2,.5,.8])+2
    classes[s['Y'][:,2]==0]=1
    rows=[]
    for j in range(6):
        for k in range(1,7):
            m=dom&(classes[j]==k)
            rows.append(dict(year=j+2014,code=k,pixels=m.sum(),km2=area[m].sum(),share=area[m].sum()/area[dom].sum()))
    csvout(A/'annual_zones.csv',rows)
    rows=[]
    # Projected FY latitude bands and descriptive boxes, no causal attribution.
    lat,lon=land['lat'][:,None],land['lon'][None,:]
    for name,a,b,c,d in [('北纬60度以北',60,90,-180,180),('北半球中纬度',30,60,-180,180),('北半球低纬度',0,30,-180,180),
                         ('南半球低纬度',-30,0,-180,180),('南纬30度以南',-90,-30,-180,180),
                         ('亚马孙示例',-12,2,-72,-54),('刚果示例',-5,5,15,30),('蒙古高原示例',42,50,95,115),
                         ('澳大利亚内陆示例',-30,-20,125,140),('青藏高原示例',28,36,80,95),('北美中部示例',35,45,-105,-95)]:
        m=dom&(lat>=a)&(lat<b)&(lon>=c)&(lon<d)
        w=area[m]
        rows.append(dict(region=name,west=c,east=d,south=a,north=b,cells=m.sum(),km2=w.sum(),
            never=np.average(cnt[m]==0,weights=w),short=np.average(z['mode'][m]==3,weights=w),
            long=np.average(z['mode'][m]>=4,weights=w),freq=np.average(cnt[m]/avail.sum(),weights=w),
            low=np.average(cnt[m]/avail.sum()<.05,weights=w)))
    csvout(A/'regions.csv',rows)
    print('stability',[(classes[k,dom]==classes[k-1,dom]).mean() for k in range(3,6)])
    # Recheck first metadata regime versus later regime on same calendar dates
    metrics=[]
    for y in range(2014,2020):
        j=(years==y)&avail&np.array([(5,29)<=(d.month,d.day)<=(9,23) for d in dates])
        seen=np.zeros(shape,'i4')
        for i in np.flatnonzero(j):
            seen+=(src[i]>=0).any(2)
        metrics.append(dict(year=y,n=j.sum(),offshore=seen[land['fraction']<.1].sum()/seen.sum(),
                   domain_fraction=seen[dom].sum()/seen.sum(),coverage=np.average(seen[dom]/j.sum(),weights=area[dom])))
    csvout(A/'early_period.csv',metrics)
    print(metrics,flush=True)
if __name__=='__main__':
    run()
