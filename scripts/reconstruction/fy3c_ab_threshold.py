"""Independent evidence for gap thresholds using training dates and pixels."""
from fy3c_ab_base import *
def run():
    data=np.load(OUT.parent/'fy3c_imputation_benchmark/run_20261201_v1/details/fixed_protocol_2018.npz')
    r,c=data['coords'][data['train_ids']].astype(int).T
    raw=archive()
    X=np.stack([raw[t,r,c] for t in np.flatnonzero(years<2018)])
    ok=(X>=0).any(2)
    wet=np.where(ok,np.maximum(X,0).sum(2)/np.maximum((X>=0).sum(2),1)*.001,np.nan)
    anomaly=wet.copy()
    for mo in range(1,13):
        f=months[:len(wet)]==mo
        anomaly[f]-=np.nansum(wet[f],0)/np.maximum(np.isfinite(wet[f]).sum(0),1)
    t=np.arange(len(wet))[:,None]
    left=np.maximum.accumulate(np.where(ok,t,-1),0)
    right=np.minimum.accumulate(np.where(ok,t,len(wet))[::-1],0)[::-1]
    rows=[]
    for d in [1,2,3,4,5,6,7,10,14,21,30,45,60,90]:
        i,j=anomaly[:-d],anomaly[d:]
        keep=np.isfinite(i)&np.isfinite(j)
        num=keep.sum(0)
        a,b=[np.where(keep,x,0) for x in (i,j)]
        a-=keep*(a.sum(0)/np.maximum(1,num))
        b-=keep*(b.sum(0)/np.maximum(1,num))
        corr=(a*b).sum(0)/np.maximum(1e-12,np.sqrt((a*a).sum(0)*(b*b).sum(0)))
        good=(num>=30)&(np.sum(a*a,0)>1e-10)&(np.sum(b*b,0)>1e-10)
        rows.append(dict(lag=d,pixels=good.sum(),median=np.median(corr[good]),p25=np.percentile(corr[good],25),p75=np.percentile(corr[good],75)))
    csvout(A/'deseasoned.csv',rows)
    # Identical centers with both bracketing dates available for a 45-day gap.
    uid,k=np.where(ok)
    keep=(uid>=31)&(uid<len(wet)-31)
    uid,k=uid[keep],k[keep]
    choose=(left[uid-23,k]>=uid-31)&(right[uid+23,k]<=uid+31)
    choose&=np.convolve(avail[:len(wet)].astype(int),np.ones(63),mode='same')[uid]==63
    uid,k=uid[choose],k[choose]
    rows=[]
    for d in [1,3,5,7,10,14,21,30,45]:
        a=left[uid-(d+1)//2,k]
        b=right[uid+d//2+1,k]
        e=abs((wet[a,k]*(b-uid)+wet[b,k]*(uid-a))/(b-a)-wet[uid,k])
        rows.append(dict(artificial_days=d,points=len(e),mae=e.mean(),median_actual_gap=np.median(b-a-1)))
    print(rows)
    csvout(A/'error_by_length.csv',rows)
if __name__=='__main__':
    run()
