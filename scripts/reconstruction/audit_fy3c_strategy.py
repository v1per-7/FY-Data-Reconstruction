"""Rebuild validation windows from original HDF and replay frozen models."""
import json
from datetime import date
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fy3c.splits import OLD,C,D,save
from fy3c.runtime import STRATEGY_MEMORY_FRACTION, configure_device
from fy3c_scale_data import cube,discover_files,ROOT
from fy3c.inference import restore,reconstruct

def audit():
    configure_device(STRATEGY_MEMORY_FRACTION)
    files=discover_files(ROOT,{2018})
    with np.load(OLD/'sample2018.npz') as h:
        m=np.concatenate([h['meta'],h['donor']])
        x=h['x']
        y=h['truth']
        score=h['score']
    raw=np.empty((len(m),31,25),'f')
    dr,dc=np.indices((5,5)).reshape(2,-1)-2
    for stamp in np.unique(m[:,2]):
        i=np.where(m[:,2]==stamp)[0]
        grid=cube(files,date(2018,int(stamp%100),1))
        raw[i]=grid[:,m[i,0,None]+dr,m[i,1,None]+dc].transpose(1,0,2)
    a,b=np.split(raw,2)
    visible=np.isfinite(b)
    np.testing.assert_allclose(a[:,:,12],y,equal_nan=True)
    np.testing.assert_allclose(np.where(visible,a,np.nan),x,equal_nan=True)
    np.testing.assert_array_equal(score,np.isfinite(y)&~visible[:,:,12])
    models=[restore(r,'blend') for r in json.loads((D/'finalists.json').read_text())['blend']]
    reference=np.load(D/'validation.npz')['blend']
    changed=a.copy()
    changed[~visible]=.75
    replay=np.where(visible,changed,np.nan)
    out=np.concatenate([reconstruct(replay[k:k+128],models) for k in range(0,len(x),128)])
    np.testing.assert_allclose(out[score],reference,atol=1e-6)
    np.testing.assert_array_equal(out[np.isfinite(x[:,:,12])],x[:,:,12][np.isfinite(x[:,:,12])])
    print('verified',len(x),score.sum(),abs(out[score]-reference).max())
    save('audit.json',dict(windows=len(x),scores=score.sum(),max_delta=abs(out[score]-reference).max(),
        status='HDF targets and donors, hidden substitution, retained observations and replay passed'))
    print(json.loads((D/'event_check.json').read_text())['mean']['blend'])
    s=json.loads((D/'scores.json').read_text())
    keys=['long','very_long','today','other','empty']
    plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':11})
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    y=np.arange(5)
    for key,d,label,col in [('cross',-.18,'跨日邻居修正','#74879b'),('blend',.18,'自适应加权网络','#00796c')]:
        values=[s[g][key] for g in keys]
        ax.barh(y+d,values,height=.31,label=label,color=col)
        for i,v in enumerate(values):
            ax.text(v+.00025,i+d,f'{v:.5f}',va='center',fontsize=10)
    ax.set_yticks(y,['至少 7 天','其中至少 14 天','当天有邻居','仅其他日期有邻居','整段无邻居'])
    ax.set_xlim(0,.027)
    ax.invert_yaxis()
    ax.axhline(1.5,color='#cfd6dd')
    ax.spines[['right','left','top']].set_visible(False)
    ax.set_xlabel('平均绝对误差（cm³/cm³），越低越好')
    ax.set_title('FY-3C  |  2018 年空间留出区长缺口重建',loc='left',pad=35)
    ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1.0),frameon=False)
    fig.savefig(C/'长缺口误差.png',dpi=175)
if __name__=='__main__':
    audit()
