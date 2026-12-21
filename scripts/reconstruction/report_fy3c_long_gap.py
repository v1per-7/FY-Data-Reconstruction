"""Verify saved results and draw paired examples without selecting by absolute VSM."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fy3c_long_gap import load,D,CORE,table,save,transfer

plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
z=load(2018)
p=load('pred_2018')
np.testing.assert_array_equal(p['idx'],z['idx'])
np.testing.assert_array_equal(p['truth'],z['y'])
np.testing.assert_allclose(p['simple'],transfer(z,2))
with (D/'paired.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
j=z['g']>=7
for k in ['direct','residual']:
    for seed in range(20261026,20261029):
        key=f'{k}_{seed}'
        assert abs(float(rows[1][key])-np.abs(p[key][j]-z['y'][j]).mean())<1e-9
        assert (D/f'fit_{key}.pt').stat().st_size>0
fig,ax=plt.subplots(figsize=(8.4,3.4),layout='constrained')
values=[float(rows[1][key]) for key in ['simple','base','residual','direct']]
ax.barh(range(4),values,color=['#00786f','#536787','#7890ad','#9aafc0'],height=.61)
ax.set_yticks(range(4),['跨日邻居修正','原同日距平','残差 CNN','直接预测 CNN'])
ax.invert_yaxis()
ax.set(xlim=(0,.029),xlabel='平均绝对误差（cm³/cm³），越低越好')
ax.set_title('2018 年模拟缺口  |  连续缺失至少 7 天，2,362 个评分点',loc='left',pad=12)
for i,v in enumerate(values):
    ax.text(v+.0004,i,f'{v:.5f}',va='center')
fig.savefig(CORE/'误差比较.png',dpi=180)
plt.close(fig)
records=[]
for i,a in np.unique(np.c_[z['i'][j],z['a'][j]],axis=0):
    f=np.flatnonzero((z['i']==i)&(z['a']==a))
    t=z['t'][f]
    if len(t)<3 or not np.any(p['simple'][f]!=p['base'][f]):
        continue
    diff=(abs(p['simple'][f]-z['y'][f])-abs(p['base'][f]-z['y'][f])).mean()
    records.append((float(diff),i,f))
fig,axes=plt.subplots(2,1,figsize=(9,5.8),layout='constrained')
examples=[]
for ax,sign,title in zip(axes,[-1,1],['改善','退化']):
    pool=sorted([v for v in records if v[0]*sign>0],key=lambda v:v[0])
    e,i,f=pool[len(pool)//2]
    t=z['t'][f]
    ax.axvspan(z['a'][f[0]]+1.5,z['b'][f[0]]+.5,color='#ebf2f6')
    ax.scatter(np.arange(31)+1,z['visible'][i,:,12],color='#687784',s=22,label='可见中心观测')
    for y,marker,c,l in [(z['y'],'o','#182939','隐藏原值'),(p['base'],'x','#cf681e','原同日距平'),(p['simple'],'+','#00786f','跨日修正')]:
        ax.scatter(t+1,y[f],marker=marker,color=c,s=56,label=l)
    ax.set_title(f'{title}案例   |   窗口 {z["idx"][f[0],0]}，像元 {z["idx"][f[0],1]}，首个评分日 {z["date"][f[0]]}',loc='left',fontsize=11)
    ax.set(xlim=(.5,31.5),ylabel='湿度（cm³/cm³）')
    examples.append(dict(window=z['idx'][f[0],0],pixel=z['idx'][f[0],1],first=z['date'][f[0]],difference=e,group_size=len(pool)))
axes[1].set_xlabel('窗口内第几天（阴影为所选缺口）')
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1.16),ncol=4,frameon=False)
fig.savefig(CORE/'缺口实例.png',dpi=180)
save('examples.json',dict(rule='median segment MAE change per sign; changed prediction and at least 3 scores',examples=examples))
events=[]
for i,a in np.unique(np.c_[z['i'][j],z['a'][j]],axis=0):
    f=np.flatnonzero((z['i']==i)&(z['a']==a))
    t=z['t'][f]
    if len(t)!=z['g'][f[0]] or not np.all(np.diff(t)==1):
        continue
    y=z['y'][f]
    peak=y.argmax()
    if peak==0 or peak>=len(t)-1 or y[peak]<=y[-1] or y[peak]<=y[0]:
        continue
    row=dict(window=z['idx'][f[0],0],pixel=z['idx'][f[0],1],date=z['date'][f[peak]])
    for name in ('base','simple','direct_20261026','residual_20261026'):
        x=p[name][f]
        row[name+'_peak_days']=abs(x.argmax()-peak)
        row[name+'_rise_error']=abs((x[peak]-x[0])-(y[peak]-y[0]))
        row[name+'_dry_error']=abs((x[peak]-x[-1])-(y[peak]-y[-1]))/(len(t)-1-peak)
    events.append(row)
if events:
    table('complete_events.csv',events)
print('Verified six checkpoints, paired predictions and indices. Events:',len(events),examples)
