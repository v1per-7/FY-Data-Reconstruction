"""Approximate common land fractions from NASA GIBS WMS classified samples, with external checks."""
from fy3c_ab_base import *
from scipy.sparse import csr_matrix
from PIL import Image
import xml.etree.ElementTree as ET
from fy3c_native_grid import latitude_area_primitive,cell_area_rows
import requests,io,time,hashlib
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import shapely
from cartopy.io.shapereader import Reader,natural_earth

CACHE=A/'gibs'
CACHE.mkdir(exist_ok=True)
ses=requests.Session()
ses.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=.8,status_forcelist=(429,500,502,503,504))))
manifest={}
def fetch(key,url,params=None):
    p=CACHE/key
    if not p.exists():
        r=ses.get(url,params=params,timeout=40)
        r.raise_for_status()
        if key.endswith('.png'):
            Image.open(io.BytesIO(r.content)).verify()
        p.write_bytes(r.content)
    manifest[key]=dict(source=url,params=params,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return p

def classified(year,water=False):
    layer='MODIS_Terra_L3_Land_Water_Mask' if water else 'MODIS_Combined_L3_IGBP_Land_Cover_Type_Annual'
    color='MODIS_Land_Water_Mask.xml' if water else 'MODIS_IGBP_Land_Cover_Type.xml'
    legend=ET.parse(fetch(color,'https://gibs.earthdata.nasa.gov/colormaps/v1.3/'+color))
    lut={}
    for v in legend.iter('ColorMapEntry'):
        if v.get('transparent')!='true' and v.get('sourceValue'):
            rgb=list(map(int,v.get('rgb').split(',')))
            lut[rgb[0]*65536+rgb[1]*256+rgb[2]]=17 if v.get('sourceValue')=='0,17' else int(v.get('sourceValue').split(',')[0])
    image=np.zeros((3600,7200),'u1')
    for i in range(2):
        for j in range(2):
            params=dict(SERVICE='WMS',VERSION='1.1.1',REQUEST='GetMap',LAYERS=layer,STYLES='',SRS='EPSG:4326',
                FORMAT='image/png',TRANSPARENT='TRUE',BBOX=f'{180*j-180},{-90*i},{180*j},{90-i*90}',WIDTH=3600,HEIGHT=1800,TIME=f'{year}-01-01')
            path=fetch(f'{layer}_{year}_{i}_{j}.png','https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi',params)
            rgb=np.asarray(Image.open(path).convert('RGBA'))
            vals=rgb[:,:,0].astype('i4')*65536+rgb[:,:,1].astype('i4')*256+rgb[:,:,2]
            out=image[i*1800:(i+1)*1800,j*3600:(j+1)*3600]
            for v,k in lut.items():
                if k<=17:
                    out[(vals==v)&(rgb[:,:,3]>0)]=k
    print(year,layer,np.bincount(image.ravel()),flush=True)
    return image

def weights(target,source):
    a=np.minimum(target[1:],target[:-1])[:,None]
    b=np.maximum(target[1:],target[:-1])[:,None]
    c=np.minimum(source[1:],source[:-1])
    d=np.maximum(source[1:],source[:-1])
    return csr_matrix(np.maximum(0,np.minimum(b,d)-np.maximum(a,c))/(b-a))

def main():
    g=grid()
    X=weights(g.lon_edges,np.linspace(-180,180,7201))
    Y=weights(latitude_area_primitive(g.lat_edges),latitude_area_primitive(np.linspace(90,-90,3601)))
    def agg(a):
        return (X@(Y@a).T).T.astype('f')
    land=[]
    dist=np.zeros((17,*shape),'f')
    for year in range(2014,2020):
        img=classified(year)
        known=agg(img>0)
        f=agg((img>0)&(img<17))
        land.append(np.divide(f,known,out=np.full_like(f,np.nan),where=known>.5))
        for k in range(17):
            dist[k]+=agg(img==k+1)/6
    land=np.stack(land)
    fraction=np.nanmedian(land,axis=0)
    ice=dist[14]/np.maximum(1e-6,dist[:16].sum(0))
    lc=dist[:16].argmax(0)+1
    lc[dist[:16].sum(0)==0]=0
    water=np.stack([agg(classified(y,True)==1) for y in [2014,2015]])
    area=cell_area_rows(g.lon_edges,g.lat_edges)[:,None]*np.ones(shape)
    good=np.nan_to_num(fraction)>=.5
    domain=good&(ice<.5)
    ne=shapely.union_all(list(Reader(natural_earth('50m','physical','land')).geometries()))
    shapely.prepare(ne)
    ref=shapely.contains_xy(ne,g.lon[None,:],g.lat[:,None])
    checks=dict(unknown=int(np.isnan(fraction).sum()),coast_agree=float((good==ref).mean()),
                land_area=float(np.nansum(fraction*area)),land=good.sum(),domain=domain.sum(),
                grid_dx=np.diff(g.x_edges)[0],grid_dy=np.diff(g.y_edges)[0],
                water_overlap=float(np.nanmean(water[:,fraction<.1])),water_interior=float(np.nanmean(water[:,fraction>.9])),
                orientation={k:float(np.mean(r==good)) for k,r in [('original',ref),('flip',ref[::-1]),('mirror',ref[:,::-1])]},
                counts={str(t):int(((fraction>=t)&(ice<.5)).sum()) for t in [.3,.5,.7]})
    js(A/'sources.json',manifest)
    print(checks)
    assert checks['coast_agree']>.92 and 120e6<checks['land_area']<170e6
    js(A/'land_audit.json',checks)
    np.savez_compressed(A/'land.npz',fraction=fraction,ice=ice,lc=lc,annual=land,dist=dist,water=water,
        domain=domain,area=area,lat=g.lat,lon=g.lon,xe=g.x_edges,ye=g.y_edges,lat_edges=g.lat_edges,lon_edges=g.lon_edges)
if __name__=='__main__':
    main()
