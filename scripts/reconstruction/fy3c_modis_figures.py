"""Native V061 mask comparison and missingness maps."""
import csv
from pathlib import Path
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap,BoundaryNorm
from fy3c_modis_native import OUT,D,L
plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':10,
    'text.color':'#173349','axes.titlecolor':'#173349','axes.unicode_minus':False})
def read(k):
    with (D/(k+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def layer(ax,x,colors,box=None):
    lon=L['lon_edges']
    lat=L['lat_edges']
    a,b,c,e=box if box else (-180,180,-86.72,86.72)
    ii=np.flatnonzero((L['lon']>=a)&(L['lon']<b))
    jj=np.flatnonzero((L['lat']>=c)&(L['lat']<e))
    y,z=jj[0],jj[-1]+1
    u,v=ii[0],ii[-1]+1
    ax.pcolormesh(lon[u:v+1],lat[y:z+1],x[y:z,u:v],cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(-.5,len(colors)),len(colors)),shading='flat')
    ax.set_xticks(np.linspace(a,b,3) if box else [-120,-60,0,60,120])
    ax.set_yticks(np.linspace(c,e,3) if box else [-60,0,60])
    ax.tick_params(length=2,colors='#566e80',labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
def figures():
    with nc.Dataset((OUT/'FY3C_MODIS_2014-2019.nc').relative_to(Path.cwd())) as f:
        delta=f['added_removed'][:].data
        new=f['study'][:].data.astype(bool)
        mode=f['mode'][:].data
        cls=f['cls'][:].data
        ice=f['ice'][:].data
        frac=f['fraction'][:].data
        old=f['previous_study'][:].data.astype(bool)
    colors=['#eff4f6','#bacbd6','#027766','#c74b33','#d7dfe9']
    labels=['区外或无分类','两版共同保留','原始产品新增','原始产品移除','冰雪主导区']
    code=np.zeros_like(mode)
    code[(ice>=.5)&(frac>=.5)]=4
    code[old&new]=1
    code[delta==1]=2
    code[delta==-1]=3
    f=plt.figure(figsize=(13.6,9.65))
    f.text(.038,.948,'用原始 MODIS 产品复核 FY-3C 研究范围',fontsize=19,weight='bold')
    f.text(.039,.902,f'2014—2019 年    |    共同保留 {(old&new).sum():,} 格    |    新增 {(delta==1).sum():,} 格    |    移除 {(delta==-1).sum():,} 格    |    全球图标记已放大，局部图按网格显示',color='#3e6074',fontsize=11)
    a=f.add_axes([.065,.381,.9,.48])
    layer(a,code,colors)
    for k in [2,3]:
        r,c=np.where(code==k)
        a.scatter(L['lon'][c],L['lat'][r],s=4,linewidths=0,c=colors[k],alpha=.86)
    boxes={r['region']:r for r in read('sample_areas')}
    for i,key in enumerate(['咸海','五大湖','中国东部沿海']):
        r=boxes[key]
        ax=f.add_axes([.065+.311*i,.101,.276,.205])
        layer(ax,code,colors,[float(r[k]) for k in ['west','east','south','north']])
        ax.set_title(f"{key}     新增 {r['added']} 格，移除 {r['removed']} 格",loc='left',pad=7,fontsize=11)
    f.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,labels)],bbox_to_anchor=(.51,.012),loc='lower center',ncol=5,frameon=False,fontsize=10)
    save(f,'01_研究范围变化')
    f,axes=plt.subplots(2,1,figsize=(11,11.5))
    f.subplots_adjust(left=.065,right=.969,top=.85,bottom=.104,hspace=.43)
    f.text(.044,.948,'原始 MODIS 掩膜下的 FY-3C 有效率与缺失分区',weight='bold',fontsize=18)
    f.text(.045,.906,f'研究区 {new.sum():,} 格    |    2014—2019 年共 1,967 份日文件    |    任一轨有值即为当日有效    |    灰色为区外',fontsize=10.5,color='#456274')
    for ax,x,t,pal,legend in [
        (axes[0],cls,'有文件日的有效率',['#63284d','#ba5b57','#eda376','#f2dca7','#6ab5aa','#19516b'],['从未有效','0–5%（不含 0）','5–20%','20–50%','50–80%','≥80%']),
        (axes[1],mode,'缺口时长和邻居可用条件',['#843d57','#c8c4b4','#478d77','#599ccb','#d99b41','#5d4b92'],['极少观测或证据不足','混合','短缺口主导','长缺口 · 同日邻居','长缺口 · 仅异日邻居','长缺口 · 整段无邻居'])]:
        layer(ax,x,['#eff4f6']+pal)
        ax.set_title(t,loc='left',fontsize=12,pad=7,weight='bold')
        ax.legend(handles=[Patch(color=c,label=v) for c,v in zip(pal,legend)],loc='upper center',bbox_to_anchor=(.5,-.085),ncol=3,frameon=False,fontsize=10)
    save(f,'02_复核后缺失分区')
if __name__=='__main__':
    figures()
