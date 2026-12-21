"""Export and plot natural FY3C gaps without extrapolating outside the study area."""
from fy3c_ab_base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
import netCDF4 as nc

P=OUT.parent/'fy3c_B2_daily_20261215'
D1=P/'details'
q=dict(np.load(D1/'daily.npz'))
l=dict(np.load(A/'land.npz'))
d=l['domain']
names=q['date']
obs,full,flag=[q[k] for k in ('obs','full','flag')]
obsraw=archive()
lon=l['lon']
lat=l['lat']
y=0
plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':10,
    'axes.spines.top':False,'axes.spines.right':False,'text.color':'#173349','axes.titlecolor':'#173349',
    'axes.unicode_minus':False,'figure.facecolor':'white'})
colors=['#eff4f7','#b4c8d5','#00786e','#d99027','#45485a','#c44564']
tags=['研究区外','原始观测','补值 · 两端有观测','补值 · 单端有观测','观测不足','预测越界']
sm=LinearSegmentedColormap.from_list('soil',['#a36532','#ddac69','#efe2b1','#96cdb5','#449a9d','#225984','#162e56'])
sm.set_bad('#c6ccd4')
c1=ListedColormap(colors)
norm=BoundaryNorm(np.arange(-.5,6),6)
def export():
    times=np.array([(date.fromisoformat(s)-START).days for s in names])
    rel=(P/'FY3C_20190713_0717_B2.nc').relative_to(Path.cwd())
    with nc.Dataset(rel,'w') as f:
        f.title='FY3C retrospective B2 example, 2019-07-13 to 2019-07-17'
        f.comment='Single 2019-06-30 to 2019-07-30 window. Study mask based on GIBS 0.05 degree imagery. Missing truth unknown.'
        for name,values,unit in [('time',times,'days since 2014-01-01'),('lat',lat,'degrees_north'),('lon',lon,'degrees_east')]:
            f.createDimension(name,len(values))
            v=f.createVariable(name,values.dtype,(name,))
            v[:]=values
            v.units=unit
        def add(name,v,dims=('time','lat','lon'),unit='1'):
            a=f.createVariable(name,v.dtype,dims,zlib=True,complevel=5,fill_value=-999.0 if v.dtype.kind=='f' else False)
            a.units=unit
            a[:]=np.ma.masked_invalid(v) if v.dtype.kind=='f' else v
            return a
        add('study',d.astype('u1'),('lat','lon'))
        add('visible_days',q['count'],('lat','lon'),'days')
        a=add('source',flag)
        a.flag_values=np.arange(6,dtype='u1')
        a.flag_meanings='outside observed filled_both_sides filled_one_side insufficient_data rejected_out_of_range'
        add('observed',obs,unit='cm3 cm-3')
        add('reconstruction',full,unit='cm3 cm-3')
        add('gap_length_in_window',q['gaps'],unit='days')
    with nc.Dataset(rel) as f:
        assert np.array_equal(f['source'][:],flag)
        np.testing.assert_array_equal(f['reconstruction'][:].filled(np.nan),full)
        for i,t in enumerate(times):
            a=obsraw[t].astype('f8')
            valid=a>=0
            n=valid.sum(2)
            expected=np.where(d&(n>0),np.maximum(a,0).sum(2)/np.maximum(1,n)/1000,np.nan).astype('f')
            np.testing.assert_array_equal(expected,obs[i])
            np.testing.assert_array_equal(obs[i][flag[i]==1],full[i][flag[i]==1])
    print('verified',rel)
def duration_check():
    # Retrospective diagnostic only. Count outward to the nearest valid day,
    # file break, or 30 days. This longer mask is never supplied to inference.
    rows=[]
    t0=dates.index(date.fromisoformat(names[0]))
    t1=dates.index(date.fromisoformat(names[-1]))
    mask=(obsraw[t0-30:t1+31]>=0).any(-1)
    for i,t in enumerate(range(t0,t1+1)):
        f=flag[i]
        gone=f>=2
        run=gone.astype('i2')
        cut=np.zeros_like(d)
        for delta in (-1,1):
            active=gone.copy()
            for n in range(1,31):
                j=t+n*delta
                if not avail[j]:
                    cut|=active
                    break
                active&=~mask[j-t0+30]
                run+=active
        assert (run>=q['gaps'][i]).all()
        for low,high in [(1,4),(4,7),(7,14),(14,30),(30,999)]:
            m=(run>=low)&(run<high)
            added=m&((f==2)|(f==3))
            rows.append(dict(date=names[i],min_days=low,known_days=m.sum(),added=added.sum(),
                 insufficient=((f==4)&m).sum(),rejected=((f==5)&m).sum(),file_cut=(cut&m).sum()))
    csvout(D1/'natural_duration.csv',rows)
    for low in [1,4,7,14,30]:
        print(low,{k:sum(r[k] for r in rows if r['min_days']==low) for k in ['known_days','added','insufficient','rejected','file_cut']})
def pic(ax,arr,bounds=None,src=False):
    if bounds is None:
        a,b,c,e=-180,180,-86.72,86.72
    else:
        a,b,c,e=bounds
    x0,x1=np.flatnonzero((lon>=a)&(lon<b))[[0,-1]]
    y0,y1=np.flatnonzero((lat>=c)&(lat<e))[[0,-1]]
    box=(slice(y0,y1+1),slice(x0,x1+1))
    kw={'norm':norm,'cmap':c1} if src else {'vmin':0,'vmax':.55,'cmap':sm}
    data=arr[box]
    xe=l['lon_edges'][x0:x1+2]
    ye=l['lat_edges'][y0:y1+2]
    p=ax.pcolormesh(xe,ye,data,shading='flat',**kw)
    if not src and not d[box].all():
        ax.pcolormesh(xe,ye,np.ma.masked_where(d[box],np.zeros_like(data)),cmap=ListedColormap([colors[0]]),shading='flat')
    ax.set_xlim(xe[0],xe[-1])
    ax.set_ylim(ye[-1],ye[0])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return p
def key(fig,im,y,big):
    cb=fig.colorbar(im,cax=fig.add_axes([.09,y,.33,.012 if big else .018]),orientation='horizontal',extend='max')
    cb.ax.tick_params(labelsize=9)
    cb.set_label('土壤体积含水量（cm³/cm³）  ·  灰色为缺失',fontsize=10)
    fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,tags)],loc='center left',
         bbox_to_anchor=(.465,y-.004),frameon=False,fontsize=10,ncol=3,columnspacing=1.7,handlelength=1.4)
def save(fig,name):
    fig.savefig(P/(name+'.png'),dpi=185,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)
def world():
    f,ax=plt.subplots(5,3,figsize=(15.5,13.6))
    f.subplots_adjust(top=.882,bottom=.095,left=.085,right=.975,hspace=.095,wspace=.037)
    f.text(.026,.962,'FY-3C   |   连续五天的全球土壤湿度试填',fontsize=20,weight='bold')
    f.text(.027,.928,'2019 年 7 月 13—17 日    /    原始观测保持不变    /    有效比例按研究区内 208,869 个网格计    /    全部湿度图共用色标',fontsize=11,color='#506578')
    for a,s in zip(ax[0],['升降轨合成观测','观测与模型补值','每格数据来源']):
        a.set_title(s,loc='left',pad=9,fontsize=13,weight='bold')
    for j,row in enumerate(ax):
        im=pic(row[0],obs[j])
        pic(row[1],full[j])
        pic(row[2],flag[j],src=True)
        row[0].text(-.025,.57,names[j][5:].replace('-',' / '),fontsize=11,weight='bold',ha='right',transform=row[0].transAxes)
        row[0].text(-.025,.405,f'{np.isfinite(obs[j,d]).mean():.1%}',ha='right',transform=row[0].transAxes,fontsize=10)
        row[0].text(-.025,.27,f'→ {np.isfinite(full[j,d]).mean():.1%}',ha='right',transform=row[0].transAxes,fontsize=10,color='#00786e')
    key(f,im,.055,True)
    save(f,'01_全球五日试填')
def local(title,bounds,filename):
    a,b,c,e=bounds
    m=d&(lon[None,:]>=a)&(lon[None,:]<b)&(lat[:,None]>=c)&(lat[:,None]<e)
    rect=int(np.count_nonzero((lon>=a)&(lon<b))*np.count_nonzero((lat>=c)&(lat<e)))
    print(title,m.sum(),rect)
    fields=[]
    f,axs=plt.subplots(3,5,figsize=(15.6,8.65))
    f.subplots_adjust(top=.80,bottom=.15,left=.09,right=.976,hspace=.088,wspace=.046)
    titlebox=f'{abs(a)}°–{abs(b)}°'+('E' if a>0 else 'W')+f'    {c}°–{e}°N'
    f.text(.028,.947,title+'   |   2019 年 7 月',weight='bold',fontsize=19)
    f.text(.029,.89,titlebox+f'     /     研究区内 {m.sum():,} 格     /     日期下方表示有效网格占比变化     /     回溯试填，使用目标日前后的观测',fontsize=11,color='#506578')
    for x,k in zip(axs[:,0],['原始观测','填补结果','数据来源']):
        x.text(-.07,.5,k,ha='right',va='center',weight='bold',fontsize=11,transform=x.transAxes)
    for j,row in enumerate(axs.T):
        im=pic(row[0],obs[j],bounds)
        pic(row[1],full[j],bounds)
        pic(row[2],flag[j],bounds,True)
        v=flag[j,m]
        before=(v==1).mean()
        after=(v<=3).mean()
        row[0].text(.5,1.204,names[j][-2:]+' 日',ha='center',weight='bold',fontsize=12,transform=row[0].transAxes)
        row[0].text(.5,1.055,f'{before:.1%}  →  {after:.1%}',ha='center',fontsize=11,color='#00786e',transform=row[0].transAxes)
        fields.append(dict(area=title,date=names[j],cells=m.sum(),original=(v==1).sum(),filled_two=(v==2).sum(),filled_one=(v==3).sum(),
                       at_least_7_days=(np.isin(v,[2,3])&(q['gaps'][j,m]>=7)).sum(),insufficient=(v==4).sum(),rejected=(v==5).sum()))
    key(f,im,.082,False)
    save(f,filename)
    return fields
if __name__=='__main__':
    export()
    duration_check()
    world()
    rows=local('中国中东部示例区',(109,118,32,38),'02_中国中东部五日试填')
    rows+=local('北美中部示例区',(-105,-95,35,45),'03_北美中部五日试填')
    csvout(D1/'regional_coverage.csv',rows)
