"""Controlled CNN trials and trainable blending of physically observable candidates."""
import json
import numpy as np
import torch
from torch import nn
from fy3c_strategy_data import D,C,OLD,save,read
from train_fy3c_scale import DEVICE,Residual,guard,features,metrics
from fy3c_long_gap import load,interval

SEEDS=[20261026,20261027,20261028]
BATCH=192


def samples(mode,epoch=0):
    annual=[]
    for yr in range(2014,2018):
        if mode in ('calendar','held'):
            with np.load(OLD/f'sample{yr}.npz') as p:
                annual.append([p[key][:5000] for key in ('x','truth','score')])
        else:
            x,donors,v=read(yr)
            visible=np.where(v[donors[:,epoch%12]],x,np.nan)
            mask=np.isfinite(x[:,:,12])&~np.isfinite(visible[:,:,12])
            assert np.all(mask.sum(1)>0) and np.all(np.isfinite(visible[:,:,12]).sum(1)>=5)
            annual.append([visible,x[:,:,12],mask])
    return tuple(np.concatenate(a) for a in zip(*annual))


def split(name):
    if name=='dev':
        z=load(2018)
        x,m=z['visible'],z['score']
        truth=np.zeros_like(m,dtype='f')
        truth[m]=z['y']
        idx=z['idx'][:,1]
    else:
        with np.load(OLD/'sample2018.npz') as p:
            x,truth,m,meta=[p[k] for k in ('x','truth','score','meta')]
        idx=(meta[:,0]//30*50+meta[:,1]//30)[np.where(m)[0]]
    raw,_=features(x)
    stats=dict(y=truth[m],idx=idx,cross=raw[:,:,2][m],same=raw[:,:,1][m],
               linear=raw[:,:,0][m],gap=raw[:,:,3][m],row=np.where(m)[0],day=np.where(m)[1])
    if name=='dev':
        np.testing.assert_allclose(stats['cross'],np.load(OLD.parent.parent/'run_20261213_v1/details/pred_2018.npz')['simple'],atol=1e-6)
    else:
        np.testing.assert_allclose(stats['cross'],np.load(OLD/'held_predictions.npz')['cross'],atol=1e-6)
    return (x,truth,m),stats


def pack(data):
    x,y,m=data
    f,_=features(x)
    assert not np.any(np.isfinite(x[:,:,12][m]))
    return [torch.as_tensor(a,device=DEVICE) for a in
            [np.nan_to_num(x),np.isfinite(x),f[:,:,2],np.nan_to_num(y),m,f[:,:,3]]]


class CNN(Residual):
    def __init__(self):
        super().__init__('standard')

    def forward(self,x,v,base):
        return super().forward(x,v,None,base)


def train(tag,seed,modeltype,train_batch,dev,stats,lr,loss_kind,epochs=50):
    name=f'{tag}_{seed}'
    done=D/(name+'.json')
    if done.exists():
        return json.loads(done.read_text())
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=modeltype().to(DEVICE)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=2,factor=.4)
    history=[]
    best=np.inf
    best_epoch=0
    j=stats['gap']>=7
    for epoch in range(1,epochs+1):
        batch=train_batch(epoch-1)
        order=rng.permutation(len(batch[0]))
        err=count=0
        for step,start in enumerate(range(0,len(order),BATCH),1):
            guard()
            model.train()
            ids=torch.as_tensor(order[start:start+BATCH],device=DEVICE)
            *inputs,y,m,g=[a[ids] for a in batch]
            p=model(*inputs)
            diff=(p-y)/.05
            if loss_kind=='mse':
                loss=diff.square()
            else:
                loss=nn.functional.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.08,reduction='none')
                if loss_kind=='long':
                    loss=loss*torch.where(g>=7,2.,1.)
            loss=(loss*m).sum()/m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            err+=(diff.detach().abs()*m).sum()*.05
            count+=m.sum()
            last=start+BATCH>=len(order)
            if not last and not (epoch==1 and step in (10,25,50,75)):
                continue
            pred=infer(model,dev)
            ae=abs(pred-stats['y'])
            val=float(ae[j].mean())
            history.append(dict(epoch=epoch,step=step,train_mae=float(err/count),dev_mae=ae.mean(),
                                dev_long=val,lr=opt.param_groups[0]['lr']))
            if val<best:
                best=val
                best_epoch=epoch
                best_step=step
                torch.save(dict(state_dict=model.state_dict(),tag=tag,seed=seed,epoch=epoch,step=step),D/(name+'.pt'))
                np.save(D/(name+'.npy'),pred)
        schedule.step(val)
        save(name+'_curve.json',history)
        if epoch-best_epoch>=7:
            break
    result=metrics(np.load(D/(name+'.npy')),stats)
    result.update(tag=tag,name=name,epoch=best_epoch,step=best_step,stop=epoch,lr=lr,loss=loss_kind)
    print(name,best_epoch,best_step,epoch,result['long'],result['mae'],flush=True)
    save(name+'.json',result)
    return result


@torch.no_grad()
def infer(model,data):
    model.eval()
    out=[]
    for i in range(0,len(data[0]),BATCH):
        guard()
        *inputs,y,m,g=[a[i:i+BATCH] for a in data]
        out.append(model(*inputs)[m].cpu().numpy())
    return np.concatenate(out)


def cached(epoch):
    k=epoch%12
    path=D/f'view{k}.npz'
    if not path.exists():
        data=pack(samples('random',k))
        np.savez(path,**{str(i):a.cpu().numpy() for i,a in enumerate(data)})
        return data
    with np.load(path) as f:
        return [torch.as_tensor(f[str(i)],device=DEVICE) for i in range(6)]


def run():
    sample,stats=split('dev')
    dev=pack(sample)
    save('plan.json',dict(seeds=SEEDS,epochs=50,patience=7,lr_reduction=.4,
         selection='2018 dev MAE for gaps of 7 days or longer; held blocks used only after freezing',
         threshold='2 percent lower long MAE and paired interval below 0, no overall MAE loss',
         batch=BATCH,masks=12,year_windows=5000,training_years=[2014,2015,2016,2017]))
    rows=[]
    for tag,lr,objective in [('calendar',.001,'mse'),('random',.001,'mse'),
                              ('dynamic',.001,'mse'),('slow',.0003,'mse'),('robust',.0003,'huber')]:
        save('progress.json',dict(stage=tag))
        if tag in ('calendar','random'):
            b=pack(samples(tag))
            get=lambda epoch:b
        else:
            get=cached
        rows.append(train(tag,SEEDS[0],CNN,get,dev,stats,lr,objective))
    save('screen.json',rows)
    save('progress.json',dict(stage='screened'))


if __name__=='__main__':
    run()
