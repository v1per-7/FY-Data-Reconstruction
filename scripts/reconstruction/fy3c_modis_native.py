"""FY-3C grid fractions from original MOD44W/MCD12Q1 V061 HDF4 tiles."""
import time, os, hashlib, re, sys, math, json, argparse
from pathlib import Path
import numpy as np
from numba import njit
from pyhdf.SD import SD,SDC
from fy3c_ab_base import ROOT,A,csvout,js,shape
sys.path.insert(0,str(ROOT/'scripts/acquisition'))
from fy3c_modis import list_tiles,location,OUT,D
sys.path.insert(0,str(ROOT/'scripts/preprocessing'))
from fy3c_native_grid import latitude_area_primitive
L=dict(np.load(A/'land.npz'))
T=D/'tiles'
T.mkdir(exist_ok=True)
DY=L['lat_edges']
DX=L['lon_edges']
FY=latitude_area_primitive(DY)
def strips(v,n,sub=1):
    # Spherical sinusoidal h/v indices use 10 degrees per tile in angular projection units.
    ymax=90-v*10.
    ye=ymax-np.arange(n*sub+1)*(10./n/sub)
    y=np.unique(np.r_[ye,DY[(DY<ye[0])&(DY>ye[-1])]])[::-1]
    mid=(y[1:]+y[:-1])/2
    r=np.floor((ymax-mid)*(n/10.)).astype('i4').clip(0,n-1)
    row=np.searchsorted(-DY,-mid)-1
    j=(row>=0)&(row<shape[0])
    wy=-np.diff(latitude_area_primitive(y))[j]/(-np.diff(FY))[row[j]]
    return r[j],row[j],wy,1/np.cos(np.deg2rad(mid[j]))

@njit(cache=True)
def integrate(x,qa,lw,water,h,r,rows,wy,invcos,west,dx,height,width):
    # Run-length integration with exact horizontal overlaps within each narrow latitude strip.
    n=x.shape[1]
    fields=6 if water else 22
    out=np.zeros((height*width,fields),np.float64)
    hist=np.zeros((256,2),np.int64)
    for z in range(x.shape[0]):
        for j in range(n):
            hist[qa[z,j],int(x[z,j]==0) if water else int(x[z,j]<17)]+=1
    for k in range(len(r)):
        src=r[k]
        y=rows[k]
        pos0=((h-18)*10.*invcos[k]-west)/dx
        step=10./n*invcos[k]/dx
        j=0
        while j<n:
            a=x[src,j]
            b=qa[src,j]
            c=lw[src,j]
            end=j+1
            while end<n and x[src,end]==a and qa[src,end]==b and lw[src,end]==c:
                end+=1
            left=max(0.,pos0+j*step)
            right=min(float(width),pos0+end*step)
            j=end
            if left>=right:
                continue
            for col in range(int(left),int(math.ceil(right))):
                w=(min(right,col+1.)-max(left,float(col)))*wy[k]
                cell=y*width+col
                if water:
                    if a>1 or b==10 or b==253 or b==255:
                        continue
                    out[cell,0]+=w
                    if a==0:
                        out[cell,1]+=w
                    if b==0:
                        out[cell,2]+=w
                    if b in (2,3,5,8):
                        out[cell,3]+=w
                        if a==0:
                            out[cell,4]+=w
                    if b==0 and a==0:
                        out[cell,5]+=w
                else:
                    if c==1 or c==2:
                        out[cell,0]+=w
                        if c==2:
                            out[cell,1]+=w
                    if a>=1 and a<=17 and b<=9:
                        out[cell,2]+=w
                        if b==1 or b==3:
                            out[cell,3]+=w
                            if a==15:
                                out[cell,4]+=w
                        else:
                            out[cell,4+int(a)]+=w
    hit=np.where(out[:,0]+out[:,2]>1e-12)[0]
    return hit,out[hit],hist

def spatial(r,x,qa,lw,sub=1):
    h,v=int(r['tile'][1:3]),int(r['tile'][4:])
    parts=strips(v,len(x),sub)
    return integrate(x,qa,lw,r['product']=='MOD44W',h,*parts,DX[0],(DX[-1]-DX[0])/shape[1],*shape)

def read(r):
    path=location(r)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==path.with_suffix('.sha256').read_text().strip()
    assert abs(path.stat().st_size/(1024**2)-float(r['size_MiB']))<.001
    water=r['product']=='MOD44W'
    keys=('water_mask','water_mask_QA') if water else ('LC_Type1','QC','LW')
    n=4800 if water else 2400
    s=SD(str(path.relative_to(Path.cwd())),SDC.READ)
    try:
        att=s.attributes()['StructMetadata.0']
        assert 'Projection=GCTP_SNSOID' in att and '6371007.181' in att
        h,v=int(r['tile'][1:3]),int(r['tile'][4:])
        for keyword,point in [('UpperLeftPointMtrs',(h-18,9-v)),('LowerRightMtrs',(h-17,8-v))]:
            found=np.fromstring(re.search(keyword+r'=\(([^)]+)\)',att).group(1),sep=',')
            np.testing.assert_allclose(found,np.array(point)*1111950.51966667,atol=.001,rtol=0)
        ary=[]
        for key in keys:
            q=s.select(key)
            a=q[:]
            q.endaccess()
            assert a.shape==(n,n) and a.dtype==np.uint8
            ary.append(a)
    finally:
        s.end()
    if water:
        ary.append(ary[0])
    return ary,digest

def dest(r):
    return T/(r['filename']+'.npz')
def tile(r,refine=False):
    ary,digest=read(r)
    hit,sums,hist=spatial(r,*ary)
    info=dict(hit=hit,amount=sums.astype('f4'),qa=hist,sha256=digest)
    assert hist.sum()==ary[0].size
    assert sums[:,0].max(initial=0)<1.00001
    if refine:
        hit2,s2,_=spatial(r,*ary,sub=4)
        ids=np.union1d(hit,hit2)
        delta=np.zeros((len(ids),sums.shape[1]))
        delta[np.searchsorted(ids,hit)]+=sums
        delta[np.searchsorted(ids,hit2)]-=s2
        info['refine_max']=np.abs(delta).max(initial=0)
        info['refine_mae']=np.abs(delta[:,1]).mean() if len(delta) else 0.
        print('check',r['product'],r['tile'],len(ids),info['refine_max'],flush=True)
    tmp=dest(r).with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**info)
    tmp.replace(dest(r))

def scan(watch):
    rows=list_tiles()
    steps=0
    while True:
        todo=[r for r in rows if not dest(r).is_file()]
        ready=[r for r in todo if location(r).is_file()]
        print('complete',len(rows)-len(todo),'ready',len(ready),flush=True)
        for r in sorted(ready,key=lambda z:(-int(z['year']),z['tile'])):
            check=r['year']=='2019' and r['tile'] in ['h27v05','h19v04','h11v04','h18v02','h12v09','h23v05','h30v11','h00v08']
            tile(r,check)
            steps+=1
            if steps%100==0:
                print('added',steps,flush=True)
        for prod in ['MOD44W','MCD12Q1']:
            for y in range(2019,2013,-1):
                output=D/f'{prod}_{y}.npz'
                if output.exists():
                    continue
                relevant=[r for r in rows if r['product']==prod and int(r['year'])==y]
                if all(dest(r).exists() for r in relevant):
                    yearly(relevant,output)
        if not watch or len(ready)==len(todo):
            break
        if not ready:
            st=json.loads((D/'download_status.json').read_text())['state']
            if st!='downloading':
                break
            time.sleep(30)

def yearly(group,output):
    water=group[0]['product']=='MOD44W'
    arrays=np.zeros((np.prod(shape),6 if water else 22),'f4')
    hist=np.zeros((256,2),'i8')
    for r in group:
        with np.load(dest(r)) as f:
            arrays[f['hit']]+=f['amount']
            hist+=f['qa']
    assert arrays[:,0].max()<1.0001
    if not water:
        np.testing.assert_allclose(arrays[:,2],arrays[:,3]+arrays[:,5:].sum(1),atol=2.e-6)
    grid=arrays.T.reshape((-1,*shape))
    with output.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,grid=grid,qa=hist)
    output.with_suffix('.part').replace(output)
    print(output.name,'fraction',grid[1].sum(),'covered old domain',grid[0][L['domain']].mean(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    scan(parser.parse_args().watch)
