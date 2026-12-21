"""Calendar month statistics by year, seasonal deficit persistence, and support distances."""
from fy3c_ab_base import *
from scipy.ndimage import distance_transform_cdt
def main():
    x=archive()
    land=dict(np.load(A/'land.npz'))
    dom=land['domain']
    W=land['area']*land['fraction']*dom
    stats=dict(np.load(A/'stats.npz'))
    rates=np.zeros((6,12,*shape),dtype='u1')
    gaps=np.zeros(shape,dtype='i4')
    nearest=np.zeros(shape,dtype='i4')
    recount=np.zeros((4,*shape),'u2')
    undef=np.zeros(shape,'u2')
    months_file=np.zeros((6,12),dtype='u1')
    dry=np.zeros((12,*shape),'u1')
    rows=[]
    # Exact nearest distance on counted pixels in the native map, with longitude wrap.
    for yr in range(2014,2020):
        for mo in range(1,13):
            dates_idx=np.flatnonzero(avail&(years==yr)&(months==mo))
            count=len(dates_idx)
            months_file[yr-2014,mo-1]=count
            if not count:
                rows.append(dict(year=yr,month=mo,files=0))
                continue
            rec=np.zeros((3,*shape),'u1')
            for t in dates_idx:
                a=x[t,:,:,0]>=0
                b=x[t,:,:,1]>=0
                union=a|b
                rec[0]+=a
                rec[1]+=b
                rec[2]+=union
                # A path to the other edge can only shorten the result if it reaches that boundary.
                dst=distance_transform_cdt(~union,metric='chessboard')
                if (dst<0).any():
                    undef+=~union
                else:
                    rim=min(shape[1],int(dst.max())+1)
                    ext=np.pad(~union,((0,0),(rim,rim)),mode='wrap')
                    dst=distance_transform_cdt(ext,metric='chessboard')[:,rim:-rim]
                    nearest+=dst
                    gaps+=(dst>0)
                    for k,r in enumerate([1,2,5,10]):
                        recount[k]+=(dst>0)&(dst<=r)
            rates[yr-2014,mo-1]=rec[2]
            if yr>=2016:
                dry[mo-1]+=(rec[2]/count<.05)
            a,b,u=[(W*q).sum()/W.sum()/count for q in rec]
            rows.append(dict(year=yr,month=mo,files=count,ascending=a,descending=b,union=u,both=a+b-u,
                             near_zero=((rec[2]/count<.05)&dom).sum()))
        print(yr,flush=True)
    np.testing.assert_array_equal(rates.sum(1),stats['Y'][:,2])
    np.testing.assert_array_equal(recount,stats['support'])
    np.testing.assert_array_equal(gaps+undef,avail.sum()-stats['Y'][:,2].sum(0).astype(int))
    monthly=np.nan_to_num(rates[2:]/months_file[2:,:,None,None])
    repeat=dry>=3
    also_good=(monthly>=.5).sum(0)>=3
    alternating=repeat.any(0)&also_good.any(0)
    csvout(A/'calendar_month.csv',rows)
    avg=np.divide(nearest,gaps,out=np.zeros(shape,'f'),where=gaps>0)
    np.savez_compressed(A/'season.npz',months_file=months_file,rates=rates,recurring=repeat,
        season=alternating,average_distance=avg,undef=undef)
    mean=nearest[dom].sum(dtype=np.int64)/gaps[dom].sum(dtype=np.int64)
    assert 1<=mean<=max(shape)
    print('recurring',int((alternating&dom).sum()),'mean',mean)
    js(A/'recurring.json',dict(cells=(alternating&dom).sum(),fraction=W[alternating].sum()/W.sum(),
        mean_distance=mean,unresolved=int(undef[dom].sum())))
if __name__=='__main__':
    main()
