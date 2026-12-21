"""Learn corrections to the cross-day baseline from observable candidate estimates."""
import json
import numpy as np
import torch
from torch import nn
from train_fy3c_strategy import D,C,SEEDS,DEVICE,save,samples,split,train,infer,metrics,features,CNN,cached,pack


def encode(x):
    raw,extra=features(x)
    v=np.isfinite(x)
    clock=np.arange(31)[None,:,None]
    anchor=v&v[:,:,12:13]
    l=np.maximum.accumulate(np.where(anchor,clock,-1),1)
    r=np.minimum.accumulate(np.where(anchor,clock,31)[:,::-1],1)[:,::-1]
    lo=np.where(l<0,r,l).clip(0,30)
    hi=np.where(r>30,l,r).clip(0,30)
    y=np.nan_to_num(x)
    a=np.take_along_axis(y,lo,1)
    b=np.take_along_axis(y,hi,1)
    n=anchor.sum(1,keepdims=True)
    good=v&(n>=2)&~v[:,:,12:13]
    dev=(y-a-(b-a)*(clock-lo)/np.maximum(1,hi-lo))*good
    # Differences are evaluated only on jointly observed dates.
    delta=y-y[:,:,12:13]
    offset=(delta*anchor).sum(1,keepdims=True)/n.clip(1)
    spread=np.sqrt((((delta-offset)*anchor)**2).sum(1,keepdims=True)/n.clip(1))
    pos=np.arange(25)
    dist=np.hypot(pos//5-2,pos%5-2)
    w=good*np.exp(-1.3*dist)/(spread+.015)*n/(n+3)
    den=w.sum(2).clip(1e-8)
    local=(dev*w).sum(2)/den
    spatial=((y-offset)*w).sum(2)/den
    lin=raw[:,:,0]
    avail=good.any(2)
    alt=(spatial-lin)*avail
    t=clock[:,:,0]
    left=np.maximum.accumulate(np.where(avail,t,-1),1)
    right=np.minimum.accumulate(np.where(avail,t,31)[:,::-1],1)[:,::-1]
    dl=np.where(left>l[:,:,12],t-left,99)
    dr=np.where(right<r[:,:,12],right-t,99)
    # Interpolate the changes between the last and next supported dates,
    # tapering towards zero at an observed center.
    dl0,dr0=extra[:,:,4]*31,extra[:,:,5]*31
    u=np.where(dl<99,dl,dl0)
    h=np.where(dr<99,dr,dr0)
    def bridge(e):
        prev=np.take_along_axis(e,left.clip(0,30),1)*(dl<99)
        nxt=np.take_along_axis(e,right.clip(0,30),1)*(dr<99)
        return np.where(avail,e,(prev*h+nxt*u)/np.maximum(1,h+u))
    change=raw[:,:,2]-lin
    direct=bridge(local)
    neighbor=bridge(alt)
    contrast=b[:,:,12]-a[:,:,12]
    med=np.nanmedian(np.where(v[:,:,12],x[:,:,12],np.nan),axis=1)
    maxgap=raw[:,:,3]
    # All residual candidates are expressed relative to the uncorrected center.
    candidates=np.stack([change,direct,neighbor,contrast,med[:,None]-lin],2)
    context=np.concatenate([extra,np.stack([lin/.3,maxgap/31,np.minimum(dl,31)/31,np.minimum(dr,31)/31,
                           direct/.05,neighbor/.05,contrast/.1,(med[:,None]-lin)/.1,
                           abs(direct-neighbor)/.05],2)],2)
    return np.concatenate([context.clip(-5,5),candidates,lin[:,:,None]],2).astype('f')


def tensors(data):
    x,y,m=data
    p=np.concatenate([encode(x[i:i+256]) for i in range(0,len(x),256)])
    assert np.isfinite(p).all()
    arr=[p,np.nan_to_num(y),m,p[:,:,10]*31]
    return [torch.as_tensor(a,device=DEVICE) for a in arr]


def views(epoch):
    f=D/f'weights_input{epoch%12}.npz'
    if f.exists():
        with np.load(f) as p:
            return [torch.as_tensor(p[str(k)],device=DEVICE) for k in range(4)]
    data=tensors(samples('random',epoch))
    np.savez_compressed(f,**{str(i):a.cpu().numpy() for i,a in enumerate(data)})
    return data


class Blend(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,6))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self,p):
        c=p[:,:,18:23]
        g=self.gate(p[:,:,:18])
        mix=torch.softmax(g[:,:,:4]+p.new_tensor([1.5,0.,-1.,-2.]),dim=2)
        change=(c[:,:,:3]*mix[:,:,:3]).sum(2)
        time=.35*torch.tanh(g[:,:,4])*c[:,:,3]+.25*torch.tanh(g[:,:,5])*c[:,:,4]
        return p[:,:,23]+change+time


def run():
    data,stats=split('dev')
    dev=tensors(data)
    p=dev[0][dev[-2]].cpu().numpy()
    np.testing.assert_allclose(p[:,23]+p[:,18],stats['cross'],atol=2e-7)
    rows=[]
    for i,label in enumerate(['weighted_bridge','offset_bridge']):
        est=p[:,23]+p[:,19+i]
        rows.append(dict(tag=label,**metrics(est,stats)))
    print(rows,flush=True)
    save('rules.json',rows)
    results=[]
    for seed in SEEDS:
        results.append(train('blend',seed,Blend,views,dev,stats,.003,'long'))
    save('blend.json',results)
    screen=json.loads((D/'screen.json').read_text())
    chosen=min(screen,key=lambda a:a['long'])
    tag=chosen['tag']
    if tag in ('calendar','random'):
        fixed=pack(samples(tag))
        get=lambda epoch:fixed
    else:
        get=__import__('train_fy3c_strategy').cached
    cnn_dev=pack(data)
    cnn=[chosen]
    for seed in SEEDS[1:]:
        cnn.append(train(tag,seed,CNN,get,cnn_dev,stats,chosen['lr'],chosen['loss']))
    save('finalists.json',dict(cnn=cnn,blend=results))


if __name__=='__main__':
    run()
