from fy3c_ab_base import *
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,BoundaryNorm,ListedColormap
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False,'text.color':'#193248','axes.titlecolor':'#193248',
                     'axes.unicode_minus':False})
l=dict(np.load(A/'land.npz'))
s=dict(np.load(A/'stats.npz'))
z=dict(np.load(A/'zones.npz'))
dur=dict(np.load(A/'duration.npz'))
d=l['domain']
total=s['Y'].sum(0).astype('i4')
missing=avail.sum()-total[2]
an=np.array([sum(avail&(years==yr)) for yr in range(2014,2020)])
mn=np.array([sum(avail&(months==mo)) for mo in range(1,13)])
def ncfile():
    path=(OUT/'FY3C_2014-2019.nc').relative_to(Path.cwd())
    with nc.Dataset(path,'w') as f:
        f.title='FY3C VSM archive and missingness, 2014-2019'
        f.comment='All available file days. Grid estimated from HDF corner centers, EPSG:3410. GIBS 0.05 degree imagery land proxy, not native MODIS HDF.'
        f.provenance='See details/A/sources.json and README. Study mask must be applied to global statistics.'
        def dim(key,value):
            f.createDimension(key,len(value))
            v=f.createVariable(key,np.asarray(value).dtype,(key,))
            v[:]=value
            return v
        dim('year',np.arange(2014,2020))
        dim('month',np.arange(1,13))
        sea=dict(np.load(A/'season.npz'))
        f.createVariable('month_files','i2',('year','month'))[:]=sea['months_file']
        dim('duration_min',np.array([1,4,7,14,30,90,180]))
        dim('threshold',np.array([7,14,30]))
        dim('orbit',np.arange(3)).long_name='0 ascending, 1 descending, 2 union'
        dim('support',np.arange(7)).long_name='same day 3/5/11/21 then 5x5 plus or minus 1/3/7 days'
        dim('kind',np.arange(3)).long_name='same day, other day only, no neighbor throughout'
        dim('igbp',np.arange(1,18))
        dim('lat',l['lat']).units='degrees_north'
        dim('lon',l['lon']).units='degrees_east'
        f.createVariable('files_by_year','i2',('year',))[:]=an
        f.createVariable('files_by_month','i2',('month',))[:]=mn
        def var(name,x,desc,extra=(),unit='1'):
            v=f.createVariable(name,'u1' if x.dtype.kind=='b' else x.dtype,tuple(extra)+('lat','lon'),zlib=True,complevel=4)
            v.long_name=desc
            v.units=unit
            v[:]=x
        var('study',d,'land >=0.5 and ice share <0.5')
        var('observed_months',sea['rates'],'union observed days for each year and month',('year','month'),'days')
        var('nearest',sea['average_distance'],'mean Chebyshev distance to same-day valid pixel on missing dates',unit='cells')
        var('repeated_low',sea['recurring'],'monthly rate below 5 percent in 3 or more years 2016-2019',('month',))
        var('seasonal',sea['season'],'both recurrent low and recurrent high months 2016-2019')
        valid=s['Y'][:,2]/an[:,None,None]
        var('persistent_low',(valid[2:]<.05).all(0)&d,'under 5 percent in each of 2016-2019, study area only')
        annual_cls=np.digitize(valid,[.05,.20,.50,.80]).astype('u1')+2
        annual_cls[valid==0]=1
        annual_cls[:,~d]=0
        var('annual_class',annual_cls,'classes as for cls, by year',('year',))
        var('calendar_days',np.array([217,365,366,365,365,365],dtype='u2')[:,None,None]-s['Y'][:,2],
            'unavailable days since 2014-05-29 including archive breaks',('year',),'days')
        for k,key in [('fraction','median land fraction'),('ice','ice fraction of land'),('lc','dominant land class IGBP')]:
            var(k,l[k],key)
        var('area',l['area'],'ellipsoid grid area',unit='km2')
        var('igbp_share',l['dist'],'mean sampled area fraction per IGBP class',('igbp',))
        var('land_by_year',l['annual'],'annual land proxy',('year',))
        var('annual_valid',s['Y'],'valid days by year',('year','orbit'),'days')
        var('monthly_valid',s['M'],'valid days by calendar month across years',('month','orbit'),'days')
        var('valid_fraction',total/avail.sum(),'observed given available files',('orbit',))
        var('calendar_fraction',total/(len(avail)-148),'observed since first file on 2014-05-29',('orbit',))
        var('paired',total[0]+total[1]-total[2],'days both orbits valid',unit='days')
        for key,title in [('maximum','longest observed absent stretch, cut at archive breaks'),('truncated','censored days')]:
            var(key,s[key],title,('orbit',),'days')
        var('calendar_max',s['actual'],'longest unavailable run since first file, including archive gaps',unit='days')
        var('segments',s['gapcnt'],'count of complete gaps',('orbit','duration_min'))
        var('gap_days',s['gapdays'],'days of complete gaps',('orbit','duration_min'),'days')
        j=s['gapcnt'][2].sum(0)>0
        for k in ['mean','p50','p90']:
            var('gap_'+k,np.where(j,dur[k],np.nan),'complete gap length '+k,unit='days')
        minimum=np.zeros((3,3,*shape),dtype='u2')
        minimum[:,:,d]=dur['observed_long']
        var('observed_long',minimum,'days in observed runs incl censored, inside study area only',('orbit','threshold'),'days')
        var('support_days',z['sup'],'missing days with one or more neighbors',('support',),'days')
        var('long_support',s['segsupport'],'support in complete long runs >=7 days',('kind',),'days')
        for key,title in [('cls','effective rate class 1 zero 2 below5 3 below20 4 below50 5 below80 6 others'),
                          ('mode','type 1 low or unknown 2 mixed 3 short 4 long same 5 long other 6 long empty'),
                          ('reps','years in 2016-19 with max minus min monthly rate >=0.5'),
                          ('dry','lowest availability month, first tie'),('corr','Pearson n>=30')]:
            var(key,z[key] if key!='dry' else np.where(total[2]>0,z[key],0),title)
        var('bias',z['bias'],'A minus D on paired days',unit='cm3 cm-3')
        var('rmsd',z['rms'],'RMS difference on paired days',unit='cm3 cm-3')
    with nc.Dataset(path) as f:
        np.testing.assert_array_equal(f['annual_valid'][:].sum(0),total)
        np.testing.assert_array_equal(f['study'][:],d)
    print(path,path.stat().st_size)
def canvas(title,nrow=2,ncol=2,size=(12.5,7.6),sub=''):
    fig,axs=plt.subplots(nrow,ncol,figsize=size,squeeze=False)
    fig.subplots_adjust(left=.05,right=.97,top=.80 if size[1]>6 else .738,bottom=.15 if size[1]>6 else .21,wspace=.12,hspace=.26)
    fig.text(.046,.949,title,fontsize=18,weight='bold',va='top')
    fig.text(.047,.949-.47/size[1],sub,fontsize=10,color='#516379',va='top')
    return fig,axs.flatten()
teal=LinearSegmentedColormap.from_list('sea',['#f2d19a','#e5e9db','#78c3b4','#34899b','#123869'])
def show(ax,val,title,cmap=teal,norm=None,mask=d):
    ax.set_facecolor('#f0f3f5')
    im=ax.pcolormesh(l['lon_edges'],l['lat_edges'],np.ma.masked_where(~mask,val),
                     cmap=cmap,norm=norm or plt.Normalize(0,100),shading='flat',rasterized=True)
    ax.set_xticks([-120,-60,0,60,120])
    ax.set_yticks([-60,0,60])
    ax.tick_params(labelsize=8,colors='#617586',length=2)
    ax.set_title(title,fontsize=11,loc='left',pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im
def finish(fig,im,name,unit='有效率（%）'):
    fig.colorbar(im,cax=fig.add_axes([.27,.068,.46,.018]),orientation='horizontal').set_label(unit,fontsize=10)
    save(fig,name)
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=165,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
def figures():
    f,ax=canvas('01   升降轨在空间上怎样互补',sub='FY-3C  ·  2014—2019 年有文件的 1,967 天  |  灰色为研究区外  |  逐网格统计')
    for a,val,tag in zip(ax,[*total[:2],total[0]+total[1]-total[2],total[2]],['升轨','降轨','同日两轨都有效','同日至少一轨有效']):
        im=show(a,val*100./avail.sum(),tag)
    finish(f,im,'01_双轨互补')
    f,ax=canvas('02   日尺度产品有效率',3,2,(12,10),'按当年有文件日数计算；2014 年起始于 5 月 29 日，2015 年有 60 天连续断档。')
    for i,a in enumerate(ax):
        im=show(a,s['Y'][i,2]*100./an[i],f'{2014+i} 年    {an[i]} 份日文件')
    finish(f,im,'02_逐年覆盖')
    f,ax=canvas('03   连续缺失时长',1,2,(13,4.9),'仅统计有文件的相邻日期  |  左图含截断段的已知长度，右图只计两端有观测的完整缺口')
    for a,val,tag,mask in [(ax[0],s['maximum'][2],'最长已知连续缺失',d),(ax[1],dur['p90'],'完整缺口长度的第 90 百分位',d&(dur['p90']>0))]:
        im=show(a,val,tag,'YlOrRd',BoundaryNorm([0,1,4,7,14,30,90,180,366],256,extend='max'),mask)
    finish(f,im,'03_持续时间','天数，超出色标上限归入最深色')
    f,ax=canvas('04   短缺口多，长缺口贡献的天数不可忽略',1,2,(12.5,5.2),'完整缺口按段与按天分别计算  |  截断段另列，不进入本图')
    for a,k,title in zip(ax,['gapcnt','gapdays'],['占完整缺口次数的比例','占完整缺口天数的比例']):
        amounts=s[k][2][:,d].sum(1)
        vals=amounts/amounts.sum()*100
        a.barh(range(7),vals,color=['#6286a1']*2+['#06796e']*5)
        a.set_yticks(range(7),['1–3','4–6','7–13','14–29','30–89','90–179','≥180'])
        a.set_xlim(0,max(vals)*1.22)
        a.invert_yaxis()
        a.set_title(title,fontsize=12)
        a.set_ylabel('天数')
        for h,v in enumerate(vals):
            a.text(v+.012*max(vals),h,f'{v:.2f}%',va='center',fontsize=9)
    f.subplots_adjust(left=.095,wspace=.36)
    save(f,'04_缺口贡献')
    f,ax=canvas('05   缺失当天和前后日期的邻居支持',sub='仅在中心缺失时统计  |  至少有一个有效近邻  |  跨日查找不穿越整日文件中断')
    for a,k,title in zip(ax,[1,2,5,6],['同日 5×5','同日 11×11','前后 3 天内 5×5','前后 7 天内 5×5']):
        im=show(a,z['sup'][k]*100./np.maximum(missing,1),title,mask=d&(missing>0))
    finish(f,im,'05_邻居支持','有邻居可用的缺失日占比（%）')
    f,ax=canvas('06   FY-3C 观测与重建条件分区',2,1,(10.4,10.8),'2014—2019 年  |  研究区 208,869 格  |  空间背景为公开 MODIS 分类图层估计')
    f.subplots_adjust(top=.85,bottom=.10,hspace=.42)
    for a,val,title,pal,tags in [
      (ax[0],z['cls'],'产品有效率',['#63284d','#ba5b57','#eda376','#f2dca7','#6ab5aa','#19516b'],['从未有效','0–5%（不含 0）','5–20%','20–50%','50–80%','≥80%']),
      (ax[1],z['mode'],'缺口特征及主要观测条件',['#843d57','#c8c4b4','#478d77','#599ccb','#d99b41','#5d4b92'],
        ['极少或证据不足','混合','短缺口主导','长缺·同日邻居','长缺·异日邻居','长缺·整段无邻居'])]:
        show(a,val,title,ListedColormap(pal),BoundaryNorm(np.arange(.5,7),6))
        a.legend(handles=[Patch(color=c,label=v) for c,v in zip(pal,tags)],loc='upper center',bbox_to_anchor=(.5,-.08),
                 ncol=3,frameon=False,fontsize=10)
    save(f,'06_重建分区')
def seasonal_plot():
    with (A/'seasonal_regions.csv').open(encoding='utf-8-sig') as fh:
        rows=list(csv.DictReader(fh))
    mat=100*np.array([[float(r[str(i)]) for i in range(1,13)] for r in rows])
    f,ax=canvas('07   哪些月份最难获得观测',1,1,(12.6,7.55),
                '2016—2019 年  |  以各月实际有文件天数为分母，按陆地面积加权  |  下半部为经纬度示例框')
    f.subplots_adjust(left=.167,right=.973,top=.79,bottom=.17)
    a=ax[0]
    im=a.imshow(mat,vmin=0,vmax=100,cmap=teal,aspect='auto')
    a.set_yticks(range(len(rows)),[r['region'].replace('示例','') for r in rows],fontsize=10)
    a.set_xticks(range(12),[f'{j}月' for j in range(1,13)],fontsize=10)
    a.xaxis.tick_top()
    a.tick_params(length=0,pad=9)
    a.axhline(4.5,color='white',lw=3)
    for spine in a.spines.values():
        spine.set_visible(False)
    for (i,j),v in np.ndenumerate(mat):
        a.text(j,i,'<1' if v<1 else f'{v:.0f}',ha='center',va='center',fontsize=10,color='white' if v>=66 else '#16344a')
    finish(f,im,'07_地区月份','当月至少一轨有效的天数占比（%）')
if __name__=='__main__':
    ncfile()
    figures()
    seasonal_plot()
