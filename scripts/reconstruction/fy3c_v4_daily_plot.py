"""Plot archived V4 outputs with a common moisture scale and explicit missing grid cells."""
from pathlib import Path
from datetime import date
import csv
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,ListedColormap,BoundaryNorm,Normalize
from matplotlib.patches import Rectangle
from fy3c.paths import EXPERIMENTS
from fy3c.calendar import archive,dates

P = EXPERIMENTS/'fy3c_v4_daily_2019'
D = P/'details'
with nc.Dataset("mask.nc",memory=(EXPERIMENTS/'fy3c_MODIS_20261215'/'FY3C_MODIS_2014-2019.nc').read_bytes()) as z:
    study = z['study'][:].data==1
    lat,lon = z['lat'][:].data,z['lon'][:].data
    never = z['frequency'][:].data[study]==0
a = archive()
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'text.color':'#15374d',
    'axes.unicode_minus':False,'figure.facecolor':'white','xtick.color':'#36566a'})
def grid(v,fill=np.nan):
    out = np.full(study.shape,fill,dtype='f')
    out[study] = v
    return out

def read(day):
    data = dict(np.load(D/f'day_{day}.npz'))
    f = data['flag']
    orig = a[dates.index(date.fromisoformat(day))][study]
    n = (orig>=0).sum(1)
    raw = np.where(n>0,np.maximum(orig,0).sum(1)/n.clip(1)/1000,np.nan).astype('f')
    np.testing.assert_array_equal(raw,data['obs'])
    np.testing.assert_array_equal(raw[n>0],data['full'][n>0])
    assert np.all(f[never]==4) and (np.isfinite(data['full'])==(f<=3)).all()
    p = data['raw_prediction']
    assert np.array_equal(f[f!=1]==5,np.isfinite(p)&((p<0)|(p>1)))
    assert np.array_equal(f[f!=1]==4,~np.isfinite(p))
    assert ((data['n91']==0)[f[f!=1]==3]).all()
    _,obs,blend,clim,absent,reject = np.bincount(f,minlength=6)
    new = blend+clim
    rec = dict(date=day,total=len(f),observed=obs,blended=blend,prior_only=clim,unsupported=absent,
               rejected=reject,before=obs/len(f),after=(obs+new)/len(f),filled_share=new/(len(f)-obs))
    print(day,*[f'{k}={v:.4f}' if isinstance(v,float) else f'{k}={v}' for k,v in list(rec.items())[1:]],flush=True)
    return rec,grid(data['obs']),grid(data['full']),grid(f,0)
days = [f'2019-{m:02d}-15' for m in (2,4,8,11)]
panels = [read(day) for day in days]
unfilled = np.stack([p[3][study]>=4 for p in panels]).all(0)
print('all 4 unfilled',unfilled.sum(),(unfilled&never).sum(),never.sum()/unfilled.sum())
with (D/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    writer = csv.DictWriter(fp,fieldnames=panels[0][0].keys())
    writer.writeheader()
    writer.writerows(p[0] for p in panels)
sea = '#f1f5f7'
missing = '#b3bdc7'
sm = LinearSegmentedColormap.from_list('sm',['#8e481d','#d28d42','#f0c979','#f3eabb','#b6dfc1','#65c4b0','#29979f','#16678b','#173d70','#16254b'],N=512)
norm = Normalize(0,.50,clip=True)
def field(data):
    v = sm(norm(data))
    v[np.isnan(data)] = matplotlib.colors.to_rgba(missing)
    v[~study] = matplotlib.colors.to_rgba(sea)
    return v
def tx(fig,x,y,t,sz=12,b=False,color='#15374d',ha='left'):
    fig.text(x,y,t,size=sz,ha=ha,va='center',weight='bold' if b else 'normal',color=color)
def bar(fig,y):
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap=sm),
                      cax=fig.add_axes([.245,y-.006,.435,.012]),orientation='horizontal',
                      ticks=np.arange(0,.51,.1),extend='max')
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,labelsize=10)
    tx(fig,.035,y,'表层体积含水量  (cm³/cm³)',12,True)
    key(fig,.744,y,'无有效值',missing)
    key(fig,.863,y,'研究区外',sea)
def key(fig,x,y,label,color):
    fig.add_artist(Rectangle((x,y-.0055),.016,.011,fc=color,ec='#ced8df',lw=.35,transform=fig.transFigure))
    tx(fig,x+.021,y,label,11)
def show(fig,rect,img):
    ax = fig.add_axes(rect)
    ax.imshow(img,interpolation='nearest',aspect='auto')
    ax.set_axis_off()
def save(fig,name):
    fig.savefig(P/name,dpi=205)
    plt.close(fig)
def comparison(regional=False):
    fig=plt.figure(figsize=(16,16.6))
    place='东亚局部' if regional else '全球'
    tx(fig,.035,.965,'FY-3C  |  '+place+'单日土壤湿度重建',24,True)
    tx(fig,.965,.965,'2019     /     V4     /     自然缺口',14,True,'#167c77','right')
    yy=(lat>=21)&(lat<=47)
    xx=(lon>=94)&(lon<=132)
    def crop(arr):
        return arr[yy][:,xx] if regional else arr[:542]
    txt='94°–132°E，21°–47°N。按经纬度显示，覆盖率按框内研究格计。' if regional else '全球 208,514 个研究格，按 FY 原生等面积网格显示。覆盖率按格数计算。'
    tx(fig,.035,.932,txt+'  所有日期共用色标，原始观测保持不变。',12,False,'#486578')
    for j,(r,o,f,g) in enumerate(panels):
        y = .893-j*.202
        for k,v in enumerate((o,f)):
            x = .035+.475*k
            ratio = np.isfinite(crop(v)).sum()/crop(study).sum()
            tx(fig,x,y,r['date']+'    原始观测' if not k else 'V4 填补后',14,True)
            tx(fig,x+.455,y,f'覆盖 {ratio:.1%}',14,True,'#147570' if k else '#486578','right')
            if regional:
                # Regular latitude samples preserve geographic proportions in regional view.
                row=np.abs(lat[:,None]-np.linspace(47,21,500)[None]).argmin(0)
                rgb=field(v)[row][:,xx]
                show(fig,[x+.073,y-.185,.309,.17],rgb)
            else:
                show(fig,[x,y-.185,.455,.17],crop(field(v)))
    bar(fig,.076)
    tx(fig,.035,.025,'回溯填补采用目标日前后各 45 天及 2014–2017 年同期观测。灰色保留无支持或预测越界的格点。未逐日剔除积雪和冻结地表。',11,False,'#486578')
    save(fig,'03_东亚局部.png' if regional else '01_全球四季对比.png')
def sources():
    fig = plt.figure(figsize=(17,10))
    tx(fig,.035,.948,'FY-3C  |  哪些地方仅靠往年同期填补？',23,True)
    tx(fig,.965,.948,'2019     /     V4     /     填补来源',14,True,'#167c77','right')
    colors=[sea,'#9ebad3','#087e78','#ed9937','#667184','#c43b61']
    for x,v,c in zip([.035,.197,.402,.619,.788],['原始观测','有窗口参考的填补','仅用历史同期背景','无可用估计','预测越界未采用'],colors[1:]):
        key(fig,x,.875,v,c)
    for j,(r,o,f,g) in enumerate(panels):
        x=.035+j%2*.477
        y=.79-j//2*.356
        tx(fig,x,y,r['date'],15,True)
        tx(fig,x+.453,y,f"新增 {r['blended']+r['prior_only']:,} 格，其中 {r['prior_only']:,} 格仅用历史背景",11,False,'#335465','right')
        show(fig,[x,y-.319,.453,.295],ListedColormap(colors)(g[:542].astype(int)))
    tx(fig,.035,.054,'橙色区域在 91 天内没有中心观测。历史背景可以反映季节水平，难以还原当天降雨或异常干旱带来的变化。',12,False,'#486578')
    save(fig,'02_全球填补来源.png')
comparison()
sources()
comparison(True)
