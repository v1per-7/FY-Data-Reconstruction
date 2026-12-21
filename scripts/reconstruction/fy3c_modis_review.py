"""Re-evaluate the existing FY archive on the native V061 MODIS study mask."""
from fy3c_modis_native import A,D,OUT,L,shape,T,dest,location,list_tiles
from fy3c_ab_base import archive,avail,years,months,csvout,js,ROOT
from pathlib import Path
import numpy as np
import json, csv, warnings, argparse
import netCDF4 as nc

def ratio(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype='f4'),where=y>0)
def median(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmedian(a,axis=0)

def combine(yrs,folder):
    qa=[]
    flags=[]
    water=[]
    coverage=[]
    quality=[]
    alt=[]
    check=[]
    zero=[]
    klass=np.zeros((17,*shape),'f8')
    lw=[]
    for year in yrs:
        with np.load(D/f'MOD44W_{year}.npz') as f,np.load(D/f'MCD12Q1_{year}.npz') as g:
            w=f['grid']
            c=g['grid']
            for name,obj in [('MOD44W',f),('MCD12Q1',g)]:
                for code,(b,a) in enumerate(obj['qa']):
                    if b+a:
                        qa.append(dict(year=year,product=name,code=code,pixels=a+b,land=a))
        wfrac=ratio(w[1],w[0])
        wfrac[w[0]<.95]=np.nan
        water.append(wfrac)
        coverage.append(w[0])
        zero.append(w[2])
        quality.append(w[3])
        alt.append(ratio(np.maximum(0,w[1]-w[4]),w[0]-w[3]))
        check.append(ratio(np.maximum(0,w[1]-w[5]),w[0]-w[2]))
        # QC 1 and 3 do not carry a usable IGBP label.
        good=c[2]>=.95
        klass+=c[5:]*good
        flags.append(good)
        lw.append(ratio(c[1],c[0]))
    csvout(folder/'quality_histogram.csv',qa)
    yearly=np.array(water)
    f=median(yearly)
    lc_n=np.sum(flags,axis=0)
    n=np.isfinite(yearly).sum(0)
    enough=min(len(yrs),4)
    land=klass[:16].sum(0)
    ice=ratio(klass[14],land)
    dominant=np.argmax(klass[:16],axis=0).astype('u1')+1
    dominant[land==0]=0
    internal=(n>=enough)&(lc_n>=enough)&(land>0)
    m=internal&(f>=.5)&(ice<.5)
    fields=dict(study=m,fraction=f,annual=yearly,lc=dominant,ice=ice,dist=(klass/len(yrs)).astype('f4'),
         supported=internal,water_years=n.astype('u1'),cover_years=lc_n.astype('u1'),
         qa0=np.mean(zero,axis=0),flagged=np.mean(quality,axis=0),water_coverage=np.mean(coverage,axis=0),
         igbp_land=(land/len(yrs)).astype('f4'),lw=median(lw),strict=median(alt),without_zero=median(check))
    return fields

def assess(fields,folder):
    with np.load(A/'stats.npz') as f:
        Y=f['Y']
        gd=f['gapdays'][2]
        gc=f['gapcnt'][2]
        seg=f['segsupport']
        cut=f['truncated'][2]
        maxgap=f['maximum'][2]
        M=f['M']
    an=np.array([np.count_nonzero(avail&(years==y)) for y in range(2014,2020)])
    freq=Y[:,2].sum(0)/avail.sum()
    with np.load(A/'season.npz') as f:
        repeat=f['season']
        monthly=f['rates']
        support=f['months_file']
    low=((Y[2:,2]/an[2:,None,None])<.05).all(0)
    complete=gd.sum(0)
    long=gd[2:].sum(0)
    never=freq==0
    typ=np.ones(shape,'u1')
    have=(freq>=.05)&(complete>0)
    typ[have]=2
    typ[have&(gd[0]>.5*complete)]=3
    j=have&(long>=.5*complete)
    typ[j]=4+seg.argmax(0)[j]
    classes=np.digitize(freq,[.05,.2,.5,.8]).astype('u1')+2
    classes[never]=1
    old=L['domain']
    with np.load(A/'zones.npz') as ref:
        np.testing.assert_array_equal(ref['mode'],typ*old)
        np.testing.assert_array_equal(ref['cls'],classes*old)
    d=fields['study']
    frac=fields['fraction']
    ok=fields['supported']
    ice=fields['ice']
    basis=ok&(ice<.5)
    def metric(name,m,f):
        w=L['area'][m]*f[m]
        def avg(x):
            return np.average(x[m],weights=w)
        longdays=long[m].sum()
        return dict(name=name,grid=m.sum(),area_km2=w.sum(),never=never[m].sum(),never_share=avg(never),
            low_cells=low[m].sum(),low_share=avg(low),freq=avg(freq),season_cells=repeat[m].sum(),
            season_share=avg(repeat),long_zone=avg(typ>=4),short_zone=avg(typ==3),
            missing=(complete[m]+cut[m]).sum(),censored=cut[m].sum(),complete=complete[m].sum(),long_days=longdays,
            long_share=longdays/complete[m].sum(),days_ge30=gd[4:,m].sum(),ge30_of_long=gd[4:,m].sum()/longdays,
            only_other=seg[1,m].sum()/longdays,added=(m&~old).sum(),removed=(old&~m).sum(),
            fy_valid_outside=Y[:,2,~m].sum()/Y[:,2].sum())
    tests=[metric('GIBS',old,L['fraction']),metric('native',d,frac)]
    for r in [.3,.7]:
        tests.append(metric(f'land_{r}',basis&(frac>=r),frac))
    required=min(len(fields['annual']),4)
    tests += [metric('water_only', (frac>=.5)&(L['ice']<.5)&(fields['water_years']>=required),frac),
              metric('ice_only',(L['fraction']>=.5)&(ice<.5)&(fields['cover_years']>=required),L['fraction']),
              metric('native_weights_on_old',old,np.where(np.isfinite(frac),frac,L['fraction'])),
              metric('class_10pct',d&(fields['igbp_land']>=.1),frac)]
    for k in ['strict','lw','without_zero']:
        u=fields[k]
        tests.append(metric(k,basis&(u>=.5),u))
    csvout(folder/'comparison.csv',tests)
    print('native',tests[1],flush=True)
    assert np.array_equal(complete+cut,avail.sum()-Y[:,2].sum(0))
    assert tests[0]['never']==25486 and old.sum()==208869
    assert not np.any(d&~np.isfinite(frac))
    assert np.array_equal(seg.sum(0),long)
    change=(d.astype('i1')-old.astype('i1'))
    W=np.where(d,L['area']*frac,0.)
    def stats(tag,m):
        k=m&d
        w=W[k]
        if not k.any():return dict(group=tag,grid=0,area_km2=0)
        def rate(x):
            return np.average(x[k],weights=w)
        return dict(group=tag,grid=k.sum(),area_km2=w.sum(),share=w.sum()/W.sum(),
            rate=rate(freq),never=rate(never),low=rate(low),season=rate(repeat),long=rate(typ>=4),short=rate(typ==3))
    groups=[]
    for key,data in [('mode',typ),('cls',classes),('igbp',fields['lc'])]:
        for i in range(1,17 if key=='igbp' else 7):
            groups.append(stats(key+'_'+str(i),data==i))
    csvout(folder/'zones.csv',groups)
    regions=[]
    with (A/'regions.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            a,b,c,e=[float(row[k]) for k in ('south','north','west','east')]
            m=(L['lat'][:,None]>=a)&(L['lat'][:,None]<b)&(L['lon'][None,:]>=c)&(L['lon'][None,:]<e)
            r=stats(row['region'],m)
            r.update(old_grid=int(row['cells']),old_rate=float(row['freq']),old_long=float(row['long']))
            regions.append(r)
    csvout(folder/'regions.csv',regions)
    rows=[]
    for i in range(7):
        q=Y[i] if i<6 else Y.sum(0)
        total=an[i] if i<6 else an.sum()
        a,b,u=[np.sum(x*W)/W.sum()/total for x in q]
        rows.append(dict(year=i+2014 if i<6 else 'pooled',files=total,ascending=a,descending=b,union=u,both=a+b-u,
             a_only=u-b,d_only=u-a,neither=1-u,never=((q[2]==0)&d).sum()))
    csvout(folder/'annual.csv',rows)
    rows=[]
    for i in range(6):
        for j in range(12):
            days=support[i,j]
            rows.append(dict(year=2014+i,month=j+1,files=days,union=(W*monthly[i,j]).sum()/W.sum()/days if days else ''))
    csvout(folder/'monthly.csv',rows)
    rows=[]
    for i,j in zip(*np.where(change!=0)):
        rows.append(dict(row=i,col=j,lat=L['lat'][i],lon=L['lon'][j],delta=change[i,j],previous_land=L['fraction'][i,j],
           land=frac[i,j],previous_ice=L['ice'][i,j],ice=ice[i,j],class_land=fields['igbp_land'][i,j],
           qa0=fields['qa0'][i,j],frequency=freq[i,j],mode=typ[i,j]))
    csvout(folder/'changed_pixels.csv',rows)
    fields.update(added_removed=change,mode=typ*d,cls=classes*d,season=repeat&d,low=low&d,
                  frequency=freq.astype('f4'),max_gap=maxgap,complete_days=complete.astype('u2'),long_days=long.astype('u2'))
    info=dict(missing_land_evidence=((frac>=.5)&~ok).sum(),weak_land_class=(d&(fields['igbp_land']<.1)).sum(),
       removed_never=(old&~d&never).sum(),added_never=(d&~old&never).sum(),
       removed_valid=(old&~d&~never).sum(),added_valid=(d&~old&~never).sum(),
       same=(old&d).sum(),agreement_iou=(old&d).sum()/(old|d).sum(),
       lc_changed=((fields['lc']!=L['lc'])&d&old).sum(),
       qa_zero=np.average(fields['qa0'][d],weights=W[d]),uncertain=np.average(fields['flagged'][d],weights=W[d]),
       transition_sea=((frac>=.5)!=(L['fraction']>=.5))[change!=0].sum(),
       variable_land=(d&(np.nan_to_num(fields['annual']).min(0)<.5)).sum(),
       in_zone_lowest_coverage=fields['water_coverage'][d].min())
    js(folder/'diagnostics.json',info)
    print(info,flush=True)
    return fields

def export(f,yrs,folder):
    path=folder/'FY3C_MODIS_2014-2019.nc'
    with nc.Dataset(path.relative_to(Path.cwd()),'w') as n:
        n.title='FY-3C native study mask and missingness, original MOD44W + MCD12Q1 Collection 6.1'
        n.comment='HDF4 surfaces on reconstructed EPSG:3410 grid. See README for support filters. No soil moisture imputation.'
        for name,values,units in [('year',np.array(yrs),'1'),('igbp',np.arange(1,18),'1'),('lat',L['lat'],'degrees_north'),('lon',L['lon'],'degrees_east')]:
            n.createDimension(name,len(values))
            var=n.createVariable(name,values.dtype,(name,))
            var.units=units
            var[:]=values
        for k,a in dict(f,area=L['area'],previous_study=L['domain'],previous_fraction=L['fraction']).items():
            dims=('lat','lon')
            if a.ndim==3:
                dims=('igbp' if k=='dist' else 'year',)+dims
            v=n.createVariable(k,'u1' if a.dtype.kind=='b' else a.dtype,dims,compression='zlib',complevel=4)
            v.units='km2' if k=='area' else 'days' if k in ('max_gap','complete_days','long_days') else '1'
            v[:]=a
            if k=='added_removed':v.long_name='1 added, -1 removed, 0 unchanged'
            if k=='annual':v.long_name='annual MOD44W land fraction'
            if k=='frequency':v.long_name='fraction of available FY dates observed in at least one orbit'
            if k=='dist':v.long_name='mean mapped area of quality screened IGBP class per FY cell, as fraction of full cell'
    with nc.Dataset(path.relative_to(Path.cwd())) as n:
        np.testing.assert_array_equal(n['study'][:],f['study'])
        np.testing.assert_array_equal(n['added_removed'][:],f['added_removed'])
        np.testing.assert_array_equal(n['mode'][:],f['mode'])
        assert np.all(n['long_days'][:]<=n['complete_days'][:])
    print(path.name,path.stat().st_size)

def run(preview=False):
    yrs=[y for y in range(2014,2020) if all((D/f'{p}_{y}.npz').exists() for p in ['MOD44W','MCD12Q1'])]
    if not preview:
        assert len(yrs)==6 and all(dest(r).exists() and location(r).exists() for r in list_tiles())
    folder=D/'test_run' if preview else D
    folder.mkdir(exist_ok=True)
    print('MODIS years',yrs)
    fields=assess(combine(yrs,folder),folder)
    export(fields,yrs,folder if preview else OUT)
if __name__=='__main__':
    run('--preview' in __import__('sys').argv)
