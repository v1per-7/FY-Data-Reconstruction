"""Recheck derived B estimates and summarize within fixed assessment masks."""
from fy3c_ab_base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,'text.color':'#193248','axes.titlecolor':'#193248',
                     'axes.unicode_minus':False})
def read(name):
    with (B/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def resample(delta,blk):
    labels,ix=np.unique(blk,return_inverse=True)
    count=np.bincount(ix)
    sumval=np.bincount(ix,weights=delta)
    draws=np.random.default_rng(20261213).integers(len(labels),size=(2000,len(labels)))
    return np.quantile(sumval[draws].sum(1)/count[draws].sum(1),[.025,.975])
def results():
    j=json.loads((B/'validation.json').read_text())
    s=json.loads((B/'frozen.json').read_text())
    w=s['winner']['tag']
    held={x['group']:x for x in read('held')}
    p=dict(np.load(B/'held_predictions.npz'))
    long=p['gap']>=7
    y=p['truth'].astype(float)
    assert long.sum()==7093 and len(y)==24754
    rm=[]
    for k in ['arms','stages','sizes','verify','repeats']:
        if k=='repeats':
            items=[json.loads((B/f'{w}_{seed}.json').read_text()) for seed in range(20261026,20261029)]
        else:
            items=s[k]
        for r in items:
            col=r['tag']+('_'+str(r['seed']) if r['seed']!=20261026 else '')
            rm.append(dict(section=k,**r,long2019=held['long'][col],all2019=held['all'][col]))
    csvout(B/'trials.csv',rm)
    key=np.c_[p['r'],p['c'],p['date']]
    vals,ids=np.unique(key[long],axis=0,return_inverse=True)
    rows=[]
    for k in ['linear','linear61','linear91','cross','MLP',w,w+'_20261027',w+'_20261028','selected']:
        err=(p[k]-y)[long]
        d=np.abs(err)-np.abs((p['MLP']-y)[long])
        lo,hi=resample(d,p['block'][long])
        unique=np.mean(np.bincount(ids,weights=np.abs(err))/np.bincount(ids))
        rows.append(dict(method=k,n=long.sum(),unique=len(vals),MAE=abs(err).mean(),
            RMSE=np.sqrt(np.mean(err**2)),bias=err.mean(),MAE_per_pixel_date=unique,delta=d.mean(),lo=lo,hi=hi))
    csvout(B/'replication.csv',rows)
    np.testing.assert_allclose([rows[-1][k] for k in ['delta','lo','hi']],[j['long'][k] for k in ['delta','lo','hi']])
    # Same points, differing information conditions only.
    rows=[]
    for label in ['held','outage','center']:
        h=dict(np.load(B/(label+'_predictions.npz')))
        z=h['gap']>=7
        for name,ref in [('IF_2_5_61','linear61'),('IF_2_5_91','linear91'),('IF_2_5_91','IF_2_5_61')]:
            e,f=[abs(h[a][z]-h['truth'][z].astype(float)) for a in [name,ref]]
            lo,hi=resample(e-f,h['block'][z])
            rows.append(dict(test=label,method=name,ref=ref,n=z.sum(),mae=e.mean(),delta=(e-f).mean(),lo=lo,hi=hi))
    csvout(B/'time_context.csv',rows)
    paired=[]
    for tag,ref in [('IF_2_5_31','IF_2_0_31'),('IF_3_0_31','IF_2_0_31'),('IF_4_0_31','IF_2_0_31'),
                    ('IF_2_5_61','IF_2_5_31'),('IF_2_5_91','IF_2_5_31'),('T1_2_5_31','T1_2_0_31')]:
        diff=(np.abs(p[tag]-y)-np.abs(p[ref]-y))[long]
        low,high=resample(diff,p['block'][long])
        paired.append(dict(model=tag,ref=ref,delta=diff.mean(),lo=low,hi=high))
    csvout(B/'components.csv',paired)
    rows=[]
    for label in ['held','center','outage']:
        with np.load(B/(label+'_predictions.npz')) as q:
            z=q['gap']>=7
            orig=q['MLP'][z].astype(float)
            true=q['truth'][z].astype(float)
            for tag in ['IF_2_5_61','IF_2_5_91']:
                width=tag.rsplit('_',1)[1]
                pred=q[tag][z].astype(float)
                lin=q['linear'+width][z]
                rows.append(dict(mask=label,context=width,
                    model_shift=np.mean(abs(pred-orig)),linear_shift=np.mean(abs(lin-orig)),
                    n=len(orig),MLP=np.mean(abs(true-orig)),linear=np.mean(abs(true-lin)),IF=np.mean(abs(true-pred))))
    csvout(B/'correction.csv',rows)
    f,ax=plt.subplots(1,2,figsize=(12,5.65))
    f.subplots_adjust(left=.08,right=.965,top=.72,bottom=.20,wspace=.25)
    f.text(.04,.924,'09   30 天断档时，延长输入能否恢复信息',weight='bold',fontsize=17)
    f.text(.04,.84,'2019 年空间留出区  |  两种遮挡在同一批 42,295 个有原始观测的格日上评分  |  31 天参照仅能看到末日',fontsize=10,color='#516379')
    for a,k,title in zip(ax,['center','outage'],['仅中心两轨同时遮挡','5×5 全部网格两轨同时遮挡']):
        r=read(k)[0]
        v=[float(r[x]) for x in ['MLP','linear61','IF_2_5_61','linear91','IF_2_5_91']]
        a.set_title(title,loc='left',weight='bold',pad=12)
        a.bar(range(5),v,color=['#ba703a','#7893ac','#147a77','#7893ac','#147a77'],width=.72)
        a.set_xticks(range(5),['原 MLP','插值 61','IF 61','插值 91','IF 91'])
        a.set_ylim(0,.041)
        for n,num in enumerate(v):
            a.text(n,num+.0009,f'{num:.5f}',ha='center',fontsize=9)
        a.grid(axis='y',color='#e3e6e9')
        a.set_axisbelow(True)
    ax[0].set_ylabel('MAE（cm³/cm³）')
    f.text(.04,.054,'数字为输入天数。该压力试验超出了训练缺口的时长范围，IF 仍在 31 天 MLP 结果上修正。',fontsize=10,color='#516379')
    f.savefig(FIG/'09_30天断档.png',dpi=170,bbox_inches='tight',pad_inches=.21)
    plt.close(f)
    fig,(a,b)=plt.subplots(1,2,figsize=(13.2,6.7),gridspec_kw={'width_ratios':[1,1.22]})
    fig.subplots_adjust(left=.14,right=.945,top=.76,bottom=.18,wspace=.62)
    fig.text(.04,.939,'08   长缺口重建的同点评估',fontsize=18,weight='bold')
    fig.text(.04,.874,'2019 年空间留出区  |  按双轨观测掩膜人工遮挡  |  7–26 天，7,093 个评分点  |  误差越低越好',fontsize=11,color='#4d6277')
    keys=['linear','linear61','cross','MLP','IF_2_5_31','IF_2_5_61','IF_2_5_91','selected']
    names=['31 天插值','61 天插值','跨日邻居修正','原 MLP','IF 31 天','IF 61 天','IF 91 天','IF 31 天三次平均']
    mae=np.array([float(held['long'][k]) for k in keys])
    a.barh(np.arange(len(keys)),mae,color=['#7893ac']*3+['#ba703a']+['#4b928c']*3+['#065f60'],height=.64)
    a.set_yticks(np.arange(len(keys)),names)
    a.invert_yaxis()
    a.set_xlim(0,mae.max()*1.24)
    a.set_title('不同方法的平均绝对误差',loc='left',pad=12,weight='bold')
    a.set_xlabel('MAE（cm³/cm³）')
    for i,x in enumerate(mae):
        a.text(x+.00027,i,f'{x:.5f}',va='center',fontsize=9)
    groups=[('long','全部长缺口'),('verylong','14–26 天'),('twosided','两端都有观测'),('onesided','仅一端有观测'),
            ('today','同日有邻居'),('other','仅异日有邻居'),('empty','整段无邻居'),('long_dom','长缺口主导区'),('long_repeated','季节反复区')]
    groups=[(k,n) for k,n in groups if k in held and held[k]['lo']]
    for i,(k,name) in enumerate(groups):
        r=held[k]
        x,lo,hi=[1000*float(r[u]) for u in ('delta','lo','hi')]
        b.plot([lo,hi],[i,i],color='#4c7988',lw=1.7)
        b.scatter(x,i,color='#0a6968' if x<0 else '#c67d44',s=36,zorder=5)
    b.axvline(0,color='#667585',ls='--',lw=1)
    b.set_title('三次平均相对原 MLP 的误差差值',loc='left',pad=12,weight='bold')
    b.set_yticks(range(len(groups)),[n+'  '+held[k]['points'] for k,n in groups],fontsize=9)
    b.invert_yaxis()
    b.set_xlabel('差值（×10⁻³ cm³/cm³）   负值为改善')
    b.grid(axis='x',color='#e3e6e9')
    fig.text(.04,.04,'IF 为在原 MLP 上增加 ImputeFormer 修正。右图数字为评分点数，横线为空间块配对重采样 95% 区间。各子组可重叠。',color='#566b80',fontsize=10)
    fig.savefig(FIG/'08_长缺口模型对照.png',dpi=170,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)
if __name__=='__main__':
    results()
