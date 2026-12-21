"""Nested scaling trials, using only 2018 development points for model selection."""
import json
import numpy as np
import torch
from torch import nn
from fy3c_scale_data import D,C,save,area
from fy3c_long_gap import bounds,load,interval
from run_fy3c_cnn_moderntcn import CNNModernTCN
from run_fy3c_spatiotemporal_pilot import InMemoryThermalGuard

torch.set_num_threads(2)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE=='cuda':
    torch.cuda.set_per_process_memory_fraction(.55)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
guard=InMemoryThermalGuard(high=73,resume=64) if DEVICE=='cuda' else lambda:None
SEED=20261026
BATCH=192
LIMIT=2400
CHECK=200


def fields(x):
    v=np.isfinite(x)
    d=np.arange(31)[None,:,None]
    anchors=v&v[:,:,12:13]
    left=np.maximum.accumulate(np.where(anchors,d,-1),axis=1)
    right=np.minimum.accumulate(np.where(anchors,d,31)[:,::-1],axis=1)[:,::-1]
    a=np.where(left<0,right,left).clip(0,30)
    b=np.where(right>30,left,right).clip(0,30)
    y=np.nan_to_num(x)
    low=np.take_along_axis(y,a,axis=1)
    high=np.take_along_axis(y,b,axis=1)
    background=low+(high-low)*(d-a)/np.maximum(1,b-a)
    lin=background[:,:,12]
    good=v&(anchors.sum(1,keepdims=True)>=2)&~v[:,:,12:13]
    count=good.sum(2)
    anomaly=np.where(good,x-background,0).sum(2)/np.maximum(count,1)
    l,r=left[:,:,12],right[:,:,12]
    day=d[:,:,0]
    gap=np.maximum(0,r-l-1)
    before=np.maximum.accumulate(np.where(count>0,day,-1),axis=1)
    after=np.minimum.accumulate(np.where(count>0,day,31)[:,::-1],axis=1)[:,::-1]
    dl=np.where(before>l,day-before,99)
    dr=np.where(after<r,after-day,99)
    distance=np.minimum(dl,dr)
    yl=np.take_along_axis(anomaly,before.clip(0,30),axis=1)
    yr=np.take_along_axis(anomaly,after.clip(0,30),axis=1)
    z=np.where(dl<dr,yl,np.where(dr<dl,yr,(yl+yr)*.5))
    seen=(v.sum(2)-v[:,:,12])
    change=np.where((seen==0)&(distance<99),z*np.exp(-distance/2),anomaly)
    dl=np.where(l>=0,day-l,31)
    dr=np.where(r<31,r-day,31)
    extra=np.stack([change/.05,anomaly/.05,count/24,seen/24,dl/31,dr/31,
                    (l<0)*1.,(r>30)*1.,np.minimum(distance,31)/31],axis=2)
    return np.stack([lin,lin+anomaly,lin+change,gap],axis=2).astype('f'),extra.astype('f')


def features(x):
    return tuple(np.concatenate(y) for y in zip(*(fields(x[i:i+384]) for i in range(0,len(x),384))))


def dataset(k):
    if k=='dev':
        z=load(2018)
        x=z['visible']
        mask=z['score']
        truth=np.zeros_like(mask,dtype='f')
        truth[mask]=z['y']
        idx=z['idx'][:,1]
        meta=None
    else:
        hold=k=='held'
        chunks=[]
        for year in ([2018] if hold else range(2014,2018)):
            with np.load(D/f'sample{year}.npz') as p:
                chunks.append([p[key][:4000 if hold else k//4] for key in ('x','truth','score','meta','donor')])
        x,truth,mask,meta,donor=(np.concatenate(c) for c in zip(*chunks))
        allowed=area()[int(hold)]
        assert all(allowed[q[:,0],q[:,1]].all() for q in (meta,donor))
        assert len(np.unique(meta[:,:3],axis=0))==len(meta)
        idx=(meta[:,0]//30*50+meta[:,1]//30)[np.where(mask)[0]]
        np.savez_compressed(D/f'index{k}.npz',meta=meta,donor=donor)
    raw,extras=features(x)
    if k=='dev':
        np.testing.assert_allclose(raw[:,:,1][mask],z['base'],atol=1e-6)
        np.testing.assert_allclose(raw[:,:,2][mask],np.load(D.parent.parent/'run_20261213_v1/details/pred_2018.npz')['simple'],atol=1e-6)
        np.testing.assert_array_equal(raw[:,:,3][mask],z['g'])
    assert not np.isfinite(x[:,:,12][mask]).any()
    assert np.isfinite(truth[mask]).all()
    stats=dict(y=truth[mask],idx=idx,linear=raw[:,:,0][mask],same=raw[:,:,1][mask],cross=raw[:,:,2][mask],
               gap=raw[:,:,3][mask],window=np.where(mask)[0],day=np.where(mask)[1])
    if meta is not None:
        stats['meta']=meta
    tensors=[np.nan_to_num(x),np.isfinite(x),extras,raw[:,:,2],np.nan_to_num(truth),mask]
    return [torch.as_tensor(a,device=DEVICE) for a in tensors],stats


class Residual(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.net=CNNModernTCN(5)
        if kind=='features':
            self.extra=nn.Linear(9,8,bias=False)
            nn.init.zeros_(self.extra.weight)

    def forward(self,x,v,extra,base):
        n=v.sum((1,2),keepdim=True).clamp_min(1)
        m=x.sum((1,2),keepdim=True)/n
        centered=torch.where(v,x-m,0.)
        s=((centered.square().sum((1,2),keepdim=True)/n)+1e-5*.14**2).sqrt().clamp_min(.014)
        img=torch.stack((centered/s,v.float()),dim=2).reshape(-1,2,5,5)
        f=self.net.spatial(img)[:,:,2,2].reshape(len(x),31,8)
        if self.kind=='features':
            f=f+self.extra(extra)
        t=self.net.temporal(f.transpose(1,2),mask=None)
        return base+self.net.readout(t).squeeze(-1)*s[:,0,:]


@torch.no_grad()
def predict(model,data):
    model.eval()
    out=[]
    for i in range(0,len(data[0]),BATCH):
        guard()
        b=[x[i:i+BATCH] for x in data]
        out.append(model(*b[:4])[b[5]].cpu().numpy())
    return np.concatenate(out)


def metrics(p,s):
    j=s['gap']>=7
    err=abs(p.astype(float)-s['y'])
    diff=err-abs(s['cross'].astype(float)-s['y'])
    ci=interval(diff[j],s['idx'][j])
    return dict(mae=err.mean(),long=err[j].mean(),delta=diff[j].mean(),ci=ci,
                enough=bool(ci[1]<0 and diff[j].mean()<=-.02*abs(s['cross'][j]-s['y'][j]).mean() and diff.mean()<=0))


def fit(k,data,dev,kind='standard',seed=SEED):
    name=f'{kind}_{k}_{seed}'
    if (D/(name+'_done.json')).exists():
        return json.loads((D/(name+'_done.json')).read_text())
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Residual(kind).to(DEVICE)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',patience=2,factor=.4,threshold=.0005)
    test,stats=dev
    j=stats['gap']>=7
    history=[]
    best=np.inf
    error=count=0
    start=k
    for step in range(1,LIMIT+1):
        if start>=k:
            order=rng.permutation(k)
            start=0
        ids=torch.as_tensor(order[start:start+BATCH],device=DEVICE)
        start+=BATCH
        guard()
        net.train()
        x,v,extra,base,y,mask=[a[ids] for a in data]
        est=net(x,v,extra,base)
        sq=(est-y).square()*mask
        loss=sq.sum()/mask.sum()/.14**2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        error+=sq.detach().sum()
        count+=mask.sum()
        if step%CHECK:
            continue
        p=predict(net,test)
        err=np.abs(p-stats['y'])
        val=float(err[j].mean())
        history.append(dict(step=step,mse=float(error/count),dev_mae=float(err.mean()),
                            dev_long=val,lr=opt.param_groups[0]['lr']))
        error=count=0
        if val<best:
            best=val
            picked=step
            torch.save(dict(state_dict=net.state_dict(),kind=kind,step=step,seed=seed,k=k),D/(name+'.pt'))
            np.save(D/(name+'_dev.npy'),p)
        sched.step(val)
        save(name+'_curve.json',history)
        if step>=1200 and step-picked>=1000:
            break
    result=metrics(np.load(D/(name+'_dev.npy')),stats)
    result.update(name=name,step=picked,stopped=step)
    print(result,flush=True)
    save(name+'_done.json',result)
    return result


def restore(name):
    ck=torch.load(D/(name+'.pt'),map_location=DEVICE,weights_only=True)
    net=Residual(ck['kind']).to(DEVICE)
    net.load_state_dict(ck['state_dict'])
    return net.eval()


def main():
    save('config.json',dict(batch=BATCH,steps=LIMIT,check=CHECK,patience=1000,seed=SEED,
         optimizer='Adam',lr=.001,scale=.14,loss='MSE',cutoff=.02,reference='cross',tau=2,
         selection='2018 development long gap MAE',threshold='at least 2% better with paired CI below zero and no overall regression'))
    dev=dataset('dev')
    save('status.json',dict(stage='training'))
    results=[]
    for k in (20000,50000):
        data,_=dataset(k)
        print('fitting',k,flush=True)
        res=fit(k,data,dev)
        results.append(res)
        if res['enough']:
            break
    choice=min(results,key=lambda r:r['long'])
    chosen=int(choice['name'].split('_')[1])
    if chosen!=k:
        data,_=dataset(chosen)
    results.append(fit(chosen,data,dev,'features'))
    save('selection.json',results)
    save('status.json',dict(stage='development_complete'))


if __name__=='__main__':
    main()
