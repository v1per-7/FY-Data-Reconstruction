"""Independent checks on tile integration, boundary changes and the FY daily archive."""
from fy3c_modis_native import *
from fy3c_ab_base import archive,avail,years,months
import netCDF4 as nc
from scipy.ndimage import binary_dilation

def audit_files():
    rows=[]
    refinement=[]
    for r in list_tiles():
        with np.load(dest(r)) as res:
            n=4800 if r['product']=='MOD44W' else 2400
            assert res['qa'].sum()==n*n
            f=location(r)
            sha=res['sha256'].item()
            assert sha==f.with_suffix('.sha256').read_text('ascii')
            rows.append(dict(filename=f.name,bytes=f.stat().st_size,sha256=sha))
            if 'refine_max' in res:
                refinement.append(dict(tile=r['tile'],year=r['year'],product=r['product'],
                  maximum=float(res['refine_max']),mean_land=float(res['refine_mae'])))
    assert len(rows)==len(set(r['filename'] for r in rows))==3798
    assert len(refinement)==16
    csvout(D/'hdf_check.csv',rows)
    csvout(D/'refinement.csv',refinement)
    print('files',len(rows),sum(a['bytes'] for a in rows),'max',max(a['maximum'] for a in refinement))

def sample(n=32):
    # Draw test pixels on coasts, ice margins and interior. Use an independent
    # equal-area quadrature in FY coordinates and sample the original HDF fields.
    with nc.Dataset((OUT/'FY3C_MODIS_2014-2019.nc').relative_to(Path.cwd())) as f:
        d=f['study'][:].data.astype(bool)
        w=f['annual'][-1].data
        ice=f['ice'][:].data
        c=f['lc'][:].data
    sets={'coasts':(w>.25)&(w<.75),'ice':(ice>.1)&(ice<.9)&(w>.7),
          'inland':(w>.95)&d,'changed':d^L['domain']}
    rows=[]
    rng=np.random.default_rng(20261215)
    cache={}
    tiles={s['tile']:s for s in list_tiles() if s['year']=='2019' and s['product']=='MOD44W'}
    from pyproj import Transformer
    proj=Transformer.from_crs('EPSG:4326','+proj=sinu +R=6371007.181 +units=m +no_defs',always_xy=True)
    for name,mask in sets.items():
        mask=mask&np.isfinite(w)
        for flat in rng.choice(np.flatnonzero(mask),n,replace=False):
            r,j=np.unravel_index(flat,shape)
            a=(np.arange(256)+.5)/256
            x,y=np.meshgrid(DX[j]+(DX[j+1]-DX[j])*a,DY[r]+(DY[r+1]-DY[r])*a)
            east,north=proj.transform(x,y)
            col=np.floor((east+20015109.354)/1111950.519666667*4800).astype('i4')
            row=np.floor((10007554.677-north)/1111950.519666667*4800).astype('i4')
            ids=(row//4800)*36+col//4800
            cells=np.full(ids.shape,253,dtype='u1')
            for idx in np.unique(ids):
                v,h=divmod(idx,36)
                key=f'h{h:02d}v{v:02d}'
                if key not in tiles:
                    continue
                if key not in cache:
                    if len(cache)>=3:
                        cache.pop(next(iter(cache)))
                    s=SD(str(location(tiles[key]).relative_to(ROOT)),SDC.READ)
                    layer=s.select('water_mask')
                    cache[key]=layer[:]
                    layer.endaccess()
                    s.end()
                use=ids==idx
                cells[use]=cache[key][row[use]%4800,col[use]%4800]
            weights=-np.diff(latitude_area_primitive(np.linspace(DY[r],DY[r+1],257)))[:,None]
            found=(weights*(cells==0)).sum()/(weights*(cells<=1)).sum()
            assert np.isfinite(found)
            rows.append(dict(group=name,row=r,col=j,lat=L['lat'][r],lon=L['lon'][j],fraction=w[r,j],
                       quadrature=found,absolute_error=abs(w[r,j]-found)))
    csvout(D/'projection_check.csv',rows)
    print('projection',len(rows),np.max([a['absolute_error'] for a in rows]),np.mean([a['absolute_error'] for a in rows]))
    assert max(a['absolute_error'] for a in rows)<.012

def gaps():
    # Independent validation of the aggregate difference on all changed cells.
    with nc.Dataset((OUT/'FY3C_MODIS_2014-2019.nc').relative_to(Path.cwd())) as f:
        d=f['study'][:].data.astype(bool)
        delta=f['added_removed'][:].data
        m=delta!=0
        r,c=np.where(m)
        g=f['complete_days'][:].data[m]
        l=f['long_days'][:].data[m]
        q=f['frequency'][:].data[m]
        maxlen=f['max_gap'][:].data[m]
        old=f['previous_study'][:].data.astype(bool)
        mode=f['mode'][:].data
        frac=f['fraction'][:].data
        cover=f['lc'][:].data
        z=f['igbp_land'][:].data
        uncertain=(d&(z<.1))|((frac>=.5)&(f['supported'][:].data==0))
    x=archive()
    visible=np.stack([(x[t,r,c]>=0).any(-1) if ok else np.zeros(len(r),bool) for t,ok in enumerate(avail)])
    np.testing.assert_allclose(visible.sum(0)/avail.sum(),q,atol=1e-7)
    runs=np.zeros((3,len(r)),'i4')
    for i in range(len(r)):
        gone=avail&~visible[:,i]
        starts,stops=np.flatnonzero(np.diff(np.r_[False,gone,False])).reshape(-1,2).T
        sizes=stops-starts
        comp=(starts>0)&(stops<len(avail))&visible[starts-1,i]&visible[stops.clip(max=len(avail)-1),i]
        runs[:,i]=sizes[comp].sum(),sizes[comp&(sizes>=7)].sum(),sizes.max(initial=0)
    np.testing.assert_array_equal(runs,np.stack((g,l,maxlen)))
    o=np.load(A/'zones.npz')['mode']
    assert (o[d&old]==mode[d&old]).all()
    rows=[]
    for i,j in zip(*np.where(uncertain)):
        rows.append(dict(row=i,col=j,latitude=L['lat'][i],longitude=L['lon'][j],included=int(d[i,j]),land=frac[i,j],
                         igbp_land=z[i,j],dominant=cover[i,j]))
    if rows:
        csvout(D/'uncertain.csv',rows)
    print('verified changed grid cells',m.sum(),'low class support',len(rows))
    regional=[]
    for caption,a,b,y1,y2 in [('咸海',57,63,43,47),('孟加拉湾北岸',87,94,19,24),('格陵兰南部',-53,-39,59,66),
             ('五大湖',-93,-75,41,49),('中国东部沿海',116,124,26,38),('内蒙古示例区',112,117,42,45)]:
        region=(L['lon'][None,:]>=a)&(L['lon'][None,:]<b)&(L['lat'][:,None]>=y1)&(L['lat'][:,None]<y2)
        regional.append(dict(region=caption,west=a,east=b,south=y1,north=y2,previous=(region&old).sum(),current=(region&d).sum(),
          added=(region&d&~old).sum(),removed=(region&~d&old).sum(),low_support=(region&uncertain).sum()))
    csvout(D/'sample_areas.csv',regional)
    print(regional)
if __name__=='__main__':
    audit_files()
    sample()
    gaps()
