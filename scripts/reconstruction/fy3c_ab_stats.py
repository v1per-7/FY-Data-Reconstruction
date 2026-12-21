"""A2-A6. Native daily support, orbital complementarity, gap censoring and zoning."""
from fy3c_ab_base import *
from scipy.ndimage import maximum_filter,maximum_filter1d
from collections import defaultdict

L=dict(np.load(A/'land.npz'))
domain=L['domain']
weights=L['area']*L['fraction']
W=weights*domain
bins=np.array([1,4,7,14,30,90,180])
def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype='f'),where=b>0)
def summary(a,both=None):
    if both is None:
        both=domain
    return float((a*W*both).sum()/max(1,(W*both).sum()))
def neighbors(union,width):
    # Center is already absent on the scoring day. For temporal support explicitly remove center.
    if width!=5:
        return maximum_filter(union,size=width,mode=('constant','wrap'))
    h=maximum_filter1d(union,5,axis=1,mode='wrap')
    tmp=np.zeros(shape,bool)
    for k in [1,2]:
        tmp[k:]|=h[:-k]
        tmp[:-k]|=h[k:]
        tmp|=np.roll(union,k,axis=1)|np.roll(union,-k,axis=1)
    return tmp

def longest(t,wet):
    if t==0:
        return
def scan():
    x=archive()
    Y=np.zeros((6,3,*shape),dtype='u2')
    M=np.zeros((12,3,*shape),dtype='u2')
    sums=np.zeros((6,*shape),'f8')
    jsums=np.zeros((12,2),'f8')
    rowdates=[]
    radius=[3,5,11,21]
    support=np.zeros((4,*shape),'u2')
    calendar=np.zeros(shape,'u2')
    actual=np.zeros_like(calendar)
    running=np.zeros((3,*shape),'u2')
    maximum=running.copy()
    truncated=running.copy()
    gapcnt=np.zeros((3,len(bins),*shape),'u2')
    gapdays=np.zeros_like(gapcnt)
    prev=np.zeros((3,*shape),bool)
    internal=np.zeros_like(prev)
    last=0
    seen=np.zeros(shape,bool)
    segsupport=np.zeros((3,*shape),'u2')
    current=np.zeros(shape,'u2')
    daily=[]
    obsfile=np.lib.format.open_memmap(A/'support_bits.npy','w+',dtype='u1',shape=(len(dates),2,(np.prod(shape)+7)//8))
    def close(v):
        for k in range(3):
            f=(running[k]>0)&v[k]&internal[k]
            ww=running[k][f]
            ind=np.flatnonzero(f)
            pos=np.searchsorted(bins,ww,side='right')-1
            gapcnt[k].reshape(len(bins),-1)[pos,ind]+=1
            gapdays[k].reshape(len(bins),-1)[pos,ind]+=ww
            if k==2:
                j=f&(running[k]>=7)
                segsupport[0,j]+=current[j]
                segsupport[1,j&seen]+=running[k,j&seen]-current[j&seen]
                segsupport[2,j&~seen]+=running[k,j&~seen]
                current[v[k]]=0
                seen[v[k]]=False
            cut=(~internal[k])&v[k]
            truncated[k,cut]+=running[k,cut]
    for t,row in enumerate(listing):
        if not avail[t]:
            if t>=148:
                calendar+=1
                np.maximum(actual,calendar,out=actual)
            if prev.any() or running.any():
                truncated+=running
                running.fill(0)
                prev.fill(False)
                internal.fill(False)
                current.fill(0)
                seen.fill(False)
            continue
        a,d=x[t,:,:,0],x[t,:,:,1]
        av,dv=a>=0,d>=0
        both=av&dv
        union=av|dv
        state=np.stack([av,dv,union])
        yr=years[t]-2014
        mo=months[t]-1
        Y[yr]+=state
        M[mo]+=state
        calendar+=1
        calendar[union]=0
        np.maximum(actual,calendar,out=actual)
        if (years[t]==2014 or t%50==0):
            daily.append(dict(date=row['date'],valid=union.sum(),offland=(union&(L['fraction']<.1)).sum()))
        assert int(both.sum())==int(row['both']) and int(union.sum())==sum(int(row[k]) for k in ['a_only','d_only','both'])
        ix=np.flatnonzero(both)
        p=a.ravel()[ix].astype('f8')*.001
        q=d.ravel()[ix].astype('f8')*.001
        for j,vec in enumerate([p,q,p*p,q*q,p*q,(p-q)**2]):
            sums[j].ravel()[ix]+=vec
        jsums[mo]+=[np.dot((p-q),W.ravel()[ix]),np.dot((p-q)**2,W.ravel()[ix])]
        close(state)
        internal[prev&~state]=True
        running+=1
        running[state]=0
        np.maximum(maximum,running,out=maximum)
        prev=state
        for j,width in enumerate(radius):
            near=neighbors(union,width)
            support[j]+=(~union)&near
            if width==5:
                seen|=near&~union
                current+=near&~union
                obsfile[t,0]=np.packbits(~union)
                obsfile[t,1]=np.packbits(near)
        if t%300==0:
            print('day',t,flush=True)
    truncated+=running
    obsfile.flush()
    np.testing.assert_array_equal(truncated+gapdays.sum(1),avail.sum()-Y.sum(0).astype('i4'))
    np.testing.assert_array_equal(segsupport.sum(0),gapdays[2,2:].sum(0))
    with np.load(ROOT/'archive/03_早期数据探索/fy3c_observation_frequency_2016/fy3c_2016_observation_counts.npz') as old:
        for j,k in enumerate(['ascending','descending','union']):
            np.testing.assert_array_equal(Y[2,j],old[k+'_count'])
    csvout(A/'alignment.csv',daily)
    np.savez_compressed(A/'stats.npz',Y=Y,M=M,sums=sums,jsums=jsums,support=support,actual=actual,
             maximum=maximum,truncated=truncated,gapcnt=gapcnt,gapdays=gapdays,segsupport=segsupport)


def temporal():
    bits=np.load(A/'support_bits.npy',mmap_mode='r')
    sizes=(1,3,7)
    add=np.zeros((3,np.prod(shape)),'u2')
    # A time window cannot cross an archive break.
    for i in np.flatnonzero(avail):
        for k,r in enumerate(sizes):
            before=max(0,i-r)
            after=min(len(avail),i+r+1)
            if not avail[before:after].all():
                before=max(before,np.where(~avail[before:i])[0][-1]+before+1 if not avail[before:i].all() else before)
                after=min(after,np.where(~avail[i:after])[0][0]+i if not avail[i:after].all() else after)
            near=np.bitwise_or.reduce(bits[before:after,1],axis=0)
            add[k]+=np.unpackbits(bits[i,0]&near,count=np.prod(shape))
    np.save(A/'temporal.npy',add.reshape(3,*shape))
    print('temporal finished')

def report():
    z=dict(np.load(A/'stats.npz'))
    Y,M=z['Y'],z['M']
    an=np.array([sum(avail&(years==yr)) for yr in range(2014,2020)])
    mn=np.array([sum(avail&(months==mo)) for mo in range(1,13)])
    y=Y.sum(0).astype('i4')
    n=y[0]+y[1]-y[2]
    p,q,p2,q2,pq,ss=z['sums']
    cov=pq-p*q/np.maximum(n,1)
    sd=np.sqrt(np.maximum(0,p2-p*p/np.maximum(1,n))*np.maximum(0,q2-q*q/np.maximum(1,n)))
    corr=ratio(cov,sd)
    corr[(n<30)|(sd<1e-9)]=np.nan
    bias=ratio(p-q,n)
    rms=np.sqrt(ratio(ss,n))
    miss=avail.sum()-y[2]
    gd=z['gapdays']
    gc=z['gapcnt']
    complete=gd[2].sum(0)
    long=gd[2,2:].sum(0)
    seg=z['segsupport']
    freq=y[2]/avail.sum()
    cls=np.digitize(freq,[.05,.20,.50,.80])+2
    cls[freq==0]=1
    cls[~domain]=0
    mode=np.zeros(shape,'u1')
    mode[domain]=1
    mode[domain&(freq>=.05)&(complete>0)]=2
    mode[domain&(freq>=.05)&(complete>0)&(gd[2,0]>.5*complete)]=3
    for k in range(3):
        mode[domain&(freq>=.05)&(complete>0)&(long>=.5*complete)&(seg.argmax(0)==k)]=k+4
    seasonal=M[:,2]/mn[:,None,None]
    # Jan-Dec observation rates, 2016-19 only, excluding partial first two years.
    bits=np.load(A/'support_bits.npy',mmap_mode='r')
    reps=np.zeros(shape,'u1')
    for yr in range(2016,2020):
        bymonth=[]
        for mo in range(1,13):
            ix=np.flatnonzero((years==yr)&avail&(months==mo))
            bymonth.append(1-np.unpackbits(bits[ix,0],axis=1,count=np.prod(shape)).mean(0).reshape(shape))
        arr=np.array(bymonth)
        reps+=(arr.max(0)-arr.min(0)>=.5)
    dry=seasonal.argmin(0)+1
    rows=[]
    def orb(label,counts,den,w=W):
        s=np.array([(c*w).sum()/w.sum() for c in counts])
        a,b,u=s
        return dict(group=label,days=den,A=a/den,D=b/den,AD=(a+b-u)/den,Aonly=(u-b)/den,Donly=(u-a)/den,
                    union=u/den,none=1-u/den)
    for yr in range(6):
        row=orb(2014+yr,Y[yr],an[yr])
        row.update(never=int(((Y[yr,2]==0)&domain).sum()),below_5pct=int(((Y[yr,2]/an[yr]<.05)&domain).sum()))
        rows.append(row)
    rows.append(orb('pooled',y,avail.sum()))
    csvout(A/'annual.csv',rows)
    monthly=[]
    for mo in range(12):
        row=orb(mo+1,M[mo],mn[mo])
        total=((M[mo,0]+M[mo,1]-M[mo,2])*W).sum()
        row.update(bias=z['jsums'][mo,0]/total,rmsd=np.sqrt(z['jsums'][mo,1]/total))
        monthly.append(row)
    csvout(A/'monthly.csv',monthly)
    bycover=[]
    for k in range(1,17):
        w=W*(L['lc']==k)
        if w.sum()==0:
            continue
        r=orb(k,y,avail.sum(),w)
        r.update(area=w.sum(),rmsd=np.sqrt((ss*w).sum()/(n*w).sum()),bias=((p-q)*w).sum()/(n*w).sum())
        bycover.append(r)
    csvout(A/'cover.csv',bycover)
    rows=[]
    for k,key in enumerate(['A','D','union']):
        for i,b in enumerate(bins):
            rows.append(dict(orbit=key,minimum=b,segments=gc[k,i,domain].sum(),pixel_days=gd[k,i,domain].sum(),
               complete_fraction=gd[k,i,domain].sum()/gd[k,:,domain].sum(),
               lower_bound_days_since_threshold=gd[k,i:,domain].sum()))
    csvout(A/'gaps.csv',rows)
    zones=[]
    for key,f in [('frequency',cls),('type',mode)]:
        for k in range(1,7):
            j=f==k
            zones.append(dict(field=key,code=k,cells=int(j.sum()),km2=W[j].sum(),share=W[j].sum()/W.sum()))
    csvout(A/'zones.csv',zones)
    sup=np.concatenate([z['support'],np.load(A/'temporal.npy')])
    totalmiss=miss[domain].sum()
    details=dict(domain=domain.sum(),area=W.sum(),never=((freq==0)&domain).sum(),
       all_low=(((Y[2:,2]/an[2:,None,None])<.05).all(0)&domain).sum(),
       seasonal=((reps>=3)&domain).sum(),missing_days=totalmiss,full=complete[domain].sum(),
       truncated=z['truncated'][2,domain].sum(),long=long[domain].sum(),count=gc[2,:,domain].sum(),
       seg=seg[:,domain].sum(1),support=sup[:,domain].sum(1)/totalmiss,
       corr=np.nanmedian(corr[domain]),paired=((n>=30)&domain).sum(),rmsd=np.sqrt((ss*W).sum()/(n*W).sum()),
       years=an,months=mn)
    print(details)
    js(A/'summary.json',details)
    np.savez_compressed(A/'zones.npz',cls=cls,mode=mode,reps=reps,corr=corr,bias=bias,rms=rms,sup=sup,dry=dry)
if __name__=='__main__':
    if not (A/'stats.npz').exists():
        scan()
    if not (A/'temporal.npy').exists():
        temporal()
    report()
