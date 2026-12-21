"""FY-3C complete gap support by gap duration. Run from project root."""
import numpy as np,sys,netCDF4 as nc
from pathlib import Path

from fy3c_ab_base import A,avail,shape,csvout
with nc.Dataset('outputs/experiments/fy3c_MODIS_20261215/FY3C_MODIS_2014-2019.nc') as ds:
 new=np.array(ds['study'][:],bool)
old=np.load(A/'land.npz')['domain']
s=np.load(A/'stats.npz')
gd=s['gapdays'][2]
gc=s['gapcnt'][2]
domains=[old,new]
for d in domains:
 print('days',gd[:,d].sum(1),'counts',gc[:,d].sum(1),'areas',d.sum())
 print('support',s['segsupport'][:,d].sum(1))
 print('>=90 share of >=7',gd[5:,d].sum()/gd[2:,d].sum())
use=(new|old)&(gd[2:].sum(0)>0)
idx=np.flatnonzero(use.ravel())
print(len(idx),'cells',flush=True)
bits=np.load(A/'support_bits.npy',mmap_mode='r')
n=len(avail)
t=np.arange(n,dtype='i2')[None,:]
summ=np.zeros((2,5,8),dtype='i8')
for step in range(0,len(idx),1200):
 k=idx[step:step+1200]
 miss=((bits[:,0,k//8].T>>(7-k%8).astype('u1')[:,None])&1).astype(bool) & avail
 near=((bits[:,1,k//8].T>>(7-k%8).astype('u1')[:,None])&1).astype(bool)
 l=np.maximum.accumulate(np.where(miss,-1,t),axis=1)
 r=np.minimum.accumulate(np.where(miss,n,t)[:,::-1],axis=1)[:,::-1]
 good=miss&(l>=0)&(r<n)&avail[l]&avail[r.clip(max=n-1)]
 span=r-l-1
 left=np.maximum.accumulate(np.where(near,t,-3000),axis=1)
 right=np.minimum.accumulate(np.where(near,t,6000)[:,::-1],axis=1)[:,::-1]
 dist=np.minimum(np.where(left>l,t-left,8000),np.where(right<r,right-t,8000))
 for j,d in enumerate(domains):
  u=good&d.ravel()[k,None]&(span>=7)
  g=np.digitize(span[u],[14,30,61,90])
  a=dist[u]
  for m,cut in enumerate([9000,0,1,3,7,14,30,7000]):
   summ[j,:,m]+=np.bincount(g[a<=cut],minlength=5)
for j,d in enumerate(domains):
 q=summ[j]
 assert q[:,0].sum()==gd[2:,d].sum()
 assert q[:,1].sum()==s['segsupport'][0,d].sum()
 assert (q[:,0]-q[:,-1]).sum()==s['segsupport'][2,d].sum()
 print('old' if j==0 else 'native','bins 7-13 14-29 30-60 61-89 90+ then all >=7 >=30')
 for row in [*q,q.sum(0),q[2:].sum(0)]:
  print(int(row[0]),'percent same,1,3,7,14,30,entire gap',np.round(row[1:]*100/row[0],3))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('outputs/experiments/fy3c_MODIS_20261215')
labels=['7–13','14–29','30–60','61–89','≥90']
rows=[]
for j,name in enumerate(['GIBS','MODIS']):
    v=summ[j]
    for k,u in zip(labels+['≥7','≥30'],[*v,v.sum(0),v[2:].sum(0)]):
        rows.append(dict(mask=name,duration=k,missing=int(u[0]),**{col:int(count) for col,count in zip(['same_day','within_1','within_3','within_7','within_14','within_30','any_in_gap'],u[1:])}))
csvout(p/'details/neighbor_by_duration.csv',rows)
plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':10,'text.color':'#18364d','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,ax=plt.subplots(figsize=(11.4,5.35))
fig.subplots_adjust(left=.085,right=.965,bottom=.21,top=.72)
fig.text(.039,.91,'缺口越长，附近日期能借到的观测越少',fontsize=18,weight='bold')
fig.text(.04,.828,'FY-3C  2014—2019 年   /   原始 MODIS 掩膜   /   中心像元缺失时，5×5 范围内至少有一个有效邻居的格日占比',color='#526a7a',fontsize=10.5)
xx=np.arange(5)
for col,title,color,offset in [(1,'当天','#567396',-.185),(4,'前后 7 天内（含当天）','#00786f',.185)]:
    v=summ[1,:,col]/summ[1,:,0]*100
    ax.bar(xx+offset,v,.344,color=color,label=title)
    for j,num in enumerate(v):
        ax.text(xx[j]+offset,num+1.6,f'{num:.1f}%',ha='center',fontsize=10,color=color,weight='bold')
ax.set_ylim(0,107)
ax.set_yticks(range(0,101,25),[str(i)+'%' for i in range(0,101,25)])
ax.set_xticks(xx,[s+' 天' for s in labels])
ax.tick_params(length=0,pad=8)
ax.legend(loc='upper right',ncol=2,frameon=False,fontsize=10.5)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#dde6eb')
fig.text(.043,.061,'仅在同一个完整缺口内寻找邻居，排除中心像元。每个缺失格日计一次，有邻居并不保证能准确恢复当天湿度。',fontsize=10,color='#526a7a')
fig.savefig(p/'04_长缺口邻居支持.png',dpi=180)
from PIL import Image
with Image.open(p/'04_长缺口邻居支持.png') as im:
    im.thumbnail((800,420))
    im.save(p/'details/04_check.png')
