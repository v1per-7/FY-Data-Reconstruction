"""Quality metadata, annual denominators, stable zones and land proxy checks."""
from fy3c_ab_base import *
import h5py
from collections import Counter
def audit_sources():
    groups=Counter()
    for r in listing:
        if r['status']!='readable':
            continue
        with h5py.File(r['path']) as f:
            def field(key):
                v=np.ravel(f.attrs[key])[0]
                return v.decode(errors='replace').strip() if isinstance(v,bytes) else str(v)
            item=tuple(field(k) for k in ['Version Of Software','Data Quality','L1 Data Quality','Data Quality Annotation',
                      'Projection Type','Standard Projection Latitude1','Standard Projection Latitude2','Standard Projection Longitude'])
            groups[(r['date'][:4],*item)]+=1
    keys=['year','software','quality','l1_quality','annotation','projection','lat1','lat2','lon']
    rows=[dict(zip(keys,key),files=n) for key,n in groups.items()]
    csvout(A/'metadata.csv',rows)
    print(len(rows))

def overview():
    l=dict(np.load(A/'land.npz'))
    s=dict(np.load(A/'stats.npz'))
    z=dict(np.load(A/'zones.npz'))
    se=dict(np.load(A/'season.npz'))
    d=l['domain']
    W=l['area']*l['fraction']
    tot=W[d].sum()
    n=s['Y'][:,2].sum(0).astype('i4')
    q=se['months_file'].sum(1)
    rates=s['Y'][:,2]/q[:,None,None]
    cls=np.digitize(rates,[.05,.2,.5,.8])+2
    cls[rates==0]=1
    yes=(rates[2:]<.05).all(0)
    masks={'never':d&(n==0),'persistent_lt5':d&yes,'repeated':d&se['season'],'variable':d&(z['reps']>=3),
           'long':d&(z['mode']>=4),'long_season':d&(z['mode']>=4)&se['season'],
           'mixed_land_30_70':(l['fraction']>=.3)&(l['fraction']<.7)&(l['ice']<.5),
           'ice_excluded':(l['fraction']>=.5)&(l['ice']>=.5),'pure':d&(l['fraction']>.9)}
    rows=[]
    for k,m in masks.items():
        rows.append(dict(mask=k,cells=m.sum(),km2=W[m].sum(),share=W[m].sum()/tot if (m<=d).all() else '',
            mean_valid=np.average(n[m],weights=W[m])/avail.sum(),water_wms=l['water'][:,m].mean()))
    csvout(A/'conditions.csv',rows)
    records=[]
    for i in range(6):
        y=2014+i
        mask=(years==y)&(np.arange(len(years))>=148)
        same=cls[i,d]==cls[i-1,d]
        records.append(dict(year=y,days=mask.sum(),files=q[i],absent=mask.sum()-q[i],
               file_fraction=np.average(rates[i,d],weights=W[d]),calendar_fraction=np.average(s['Y'][i,2,d],weights=W[d])/mask.sum(),
               adjacent_class_agreement=same.mean() if i>=3 else ''))
    records.append(dict(year='pooled',days=sum(a['days'] for a in records),files=avail.sum(),absent=(~avail[148:]).sum(),
                file_fraction=np.average(n[d],weights=W[d])/avail.sum(),calendar_fraction=np.average(n[d],weights=W[d])/len(avail[148:])))
    csvout(A/'calendar.csv',records)
    rows=[]
    with (A/'regions.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            a,b,c,e=[float(row[k]) for k in ('south','north','west','east')]
            m=d&(l['lat'][:,None]>=a)&(l['lat'][:,None]<b)&(l['lon'][None,:]>=c)&(l['lon'][None,:]<e)
            freq=np.average(se['rates'][2:,:,m].sum(0),axis=1,weights=W[m])/se['months_file'][2:].sum(0)
            rows.append(dict(region=row['region'],repeated=W[m&se['season']].sum()/W[m].sum(),
                    persistent=W[m&yes].sum()/W[m].sum(),**{str(j+1):v for j,v in enumerate(freq)}))
    csvout(A/'seasonal_regions.csv',rows)
    # Sensitivity to the gap length rule, fixed complete-gap denominator.
    complete=s['gapdays'][2].sum(0)
    rows=[]
    for j,threshold in enumerate([7,14,30]):
        h=s['gapdays'][2,j+2:].sum(0)
        for fraction in [.4,.5,.6]:
            m=d&(complete>0)&(n/avail.sum()>=.05)&(h>=fraction*complete)
            rows.append(dict(threshold=threshold,long_share=fraction,cells=m.sum(),km2=W[m].sum(),share=W[m].sum()/tot))
    csvout(A/'zone_sensitivity.csv',rows)
    assert rows[1]['cells']==masks['long'].sum()
    print(records[-1],rows[1])
if __name__=='__main__':
    audit_sources()
    overview()
