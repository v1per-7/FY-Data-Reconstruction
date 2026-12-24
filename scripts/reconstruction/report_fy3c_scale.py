"""Held block validation and original-grid examples."""
import json
import csv
from datetime import date
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from fy3c_scale_data import D,C,save,cube,discover_files,ROOT,area
from train_fy3c_scale import dataset,predict,restore
from fy3c.metrics import metrics
from fy3c.features import features
from fy3c.runtime import STRATEGY_MEMORY_FRACTION, configure_device

plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':11,'text.color':'#17324a','axes.labelcolor':'#17324a'})


def validate():
    selection=json.loads((D/'selection.json').read_text())
    winner=min(selection,key=lambda e:e['long'])['name']
    save('frozen.json',dict(cnn=winner,primary='cross',models=[r['name'] for r in selection]))
    x,s=dataset('held')
    models={r['name']:predict(restore(r['name']),x) for r in selection}
    assert all(np.isfinite(v).all() for v in models.values())
    np.savez_compressed(D/'held_predictions.npz',**s,**models)
    summaries={}
    for k,p in dict(linear=s['linear'],same=s['same'],cross=s['cross'],**models).items():
        summaries[k]=metrics(p,s)
    meta=s['meta']
    j=s['gap']>=7
    iday=meta[s['window'],2]
    dates=np.array([np.datetime64(f'{int(d//100)}-{int(d%100):02}-01') for d in iday])+s['day'].astype('timedelta64[D]')
    q=dates.astype('datetime64[M]').astype(int)%12//3
    groups=[('all',j),('14+',s['gap']>=14)]
    for n in range(4):
        groups.append((f'Q{n+1}',j&(q==n)))
    for n in np.unique(meta[:,4]):
        groups.append((f'zone{n}',j&(meta[s['window'],4]==n)))
    for n in range(3):
        groups.append((f'missing{n}',j&(np.digitize(meta[s['window'],3],[13,22])==n)))
    rows=[]
    for name,where in groups:
        if not where.any():
            continue
        row=dict(group=name,points=where.sum(),blocks=len(np.unique(s['idx'][where])))
        for key,p in dict(linear=s['linear'],same=s['same'],cross=s['cross'],**models).items():
            row[key]=abs(p[where]-s['y'][where]).mean()
        rows.append(row)
    with (D/'held_by_group.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    audit={}
    for k in ('20000','50000','held'):
        path=D/f'index{k}.npz'
        if not path.exists():
            continue
        with np.load(path) as f:
            m=f['meta']
            audit[k]=dict(pixels=len(np.unique(m[:,:2],axis=0)),blocks=len(np.unique(m[:,:2]//30,axis=0)),
                          zones=len(np.unique(m[:,4])),quarters=np.bincount((m[:,2]%100-1)//3),
                          availability=np.bincount(np.digitize(m[:,3],[13,22])))
    if '50000' in audit:
        small=np.load(D/'index20000.npz')['meta'].reshape(4,5000,-1)
        large=np.load(D/'index50000.npz')['meta'].reshape(4,12500,-1)
        np.testing.assert_array_equal(large[:,:5000],small)
    save('audit.json',audit)
    save('held_summary.json',summaries)
    print(winner,audit,summaries,rows[:6],flush=True)


def maps():
    files=discover_files(ROOT,{2018})
    _,hold=area()
    with np.load(D/'indexheld.npz') as f:
        blocks=np.unique(f['meta'][:,:2]//30,axis=0)
    cases=[]
    used=[]
    for month in [1,4,7,10]:
        x=cube(files,date(2018,month,1))
        candidates=[]
        for br,bc in blocks:
            r,c=int(br*30+4),int(bc*30+4)
            if r+24>=586 or c+24>=1383:
                continue
            tile=x[:,r:r+22,c:c+22]
            valid=np.isfinite(tile)
            eligible=valid.sum(0)>=5
            for t in range(10,21):
                a=(~valid[t]&eligible).sum()
                b=valid[t].sum()
                candidates.append((min(a,b)+.15*(a+b),r,c,t))
        if month in (1,7):
            applicable=[z for z in candidates if not used or max(abs(z[1]-used[0][0]),abs(z[2]-used[0][1]))>=90]
            _,r,c,t=max(applicable)
            used.append((r,c))
        else:
            r,c=used[-1]
            _,r,c,t=max(z for z in candidates if z[1:3]==(r,c))
        dr,dc=np.indices((5,5)).reshape(2,-1)-2
        rr,cc=np.indices((22,22)).reshape(2,-1)
        patches=x[:,rr[:,None]+r+dr,cc[:,None]+c+dc].transpose(1,0,2)
        orig=patches[:,t,12].copy()
        v=np.isfinite(patches[:,:,12])
        eligible=~v[:,t]&(v.sum(1)>=5)
        raw,extra=features(patches)
        fill=np.where(eligible,raw[:,t,2],orig)
        np.testing.assert_array_equal(fill[v[:,t]],orig[v[:,t]])
        source=np.where(v[:,t],1,np.where(eligible,2,0))
        cases.append(dict(r=r,c=c,month=month,day=t+1,orig=orig.reshape(22,22),
                          fill=fill.reshape(22,22),source=source.reshape(22,22)))
    np.savez_compressed(D/'local.npz',**{k:np.array([z[k] for z in cases]) for k in cases[0]})
    save('local.json',[dict(r=z['r'],c=z['c'],month=z['month'],day=z['day'],counts=np.bincount(z['source'].ravel(),minlength=3)) for z in cases])
    print((D/'local.json').read_text())
    cmap=LinearSegmentedColormap.from_list('wet',['#b8783a','#e7c589','#faf0d4','#82c8ba','#23849b','#16376c'])
    cmap.set_bad('#e2e6eb')
    fig,axes=plt.subplots(4,3,figsize=(8.5,10))
    fig.subplots_adjust(left=.22,right=.97,top=.88,bottom=.105,wspace=.1,hspace=.12)
    fig.text(.04,.96,'FY-3C   |   局部自然缺口填补',fontsize=19,weight='bold')
    fig.text(.04,.924,'2018 年    每幅为 22 × 22 原生网格    前两列共用湿度色标    灰色为缺测',fontsize=10)
    for col,title in enumerate(['原始观测','跨日修正后','数值来源']):
        axes[0,col].set_title(title,pad=8)
    for i,z in enumerate(cases):
        for k,key in enumerate(['orig','fill','source']):
            ax=axes[i,k]
            if k<2:
                im=ax.imshow(z[key],vmin=0,vmax=.5,cmap=cmap,interpolation='nearest')
            else:
                ax.imshow(z[key],vmin=0,vmax=2,cmap=ListedColormap(['#e2e6eb','#335975','#ed9541']),interpolation='nearest')
            ax.set_axis_off()
        label='甲' if i<2 else '乙'
        a=axes[i,0]
        a.text(-.12,.72,f"区域{label}   {z['month']:02}月{z['day']:02}日",transform=a.transAxes,ha='right',weight='bold',fontsize=11)
        a.text(-.12,.51,f"起始行列   {z['r']}, {z['c']}",transform=a.transAxes,ha='right',fontsize=9)
        a.text(-.12,.30,f"补入 {np.sum(z['source']==2)} 格",transform=a.transAxes,ha='right',fontsize=10)
    bar=fig.colorbar(im,cax=fig.add_axes([.065,.057,.47,.015]),orientation='horizontal',extend='max')
    bar.set_label('体积土壤湿度（cm³/cm³）')
    for x,col,label in [(.585,'#335975','观测'),(.71,'#ed9541','填补'),(.835,'#e2e6eb','留空')]:
        fig.text(x,.055,'■',color=col,fontsize=16)
        fig.text(x+.03,.056,label,fontsize=10)
    fig.savefig(C/'局部自然缺口填补.png',dpi=170)
    fig.savefig(D/'preview.png',dpi=80)
    plt.close(fig)


if __name__=='__main__':
    configure_device(STRATEGY_MEMORY_FRACTION)
    validate()
    maps()
    save('status.json',dict(stage='complete'))
