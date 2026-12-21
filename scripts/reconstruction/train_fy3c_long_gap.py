"""Stage 3: paired pilot on fixed training transfers. Keep the original CNN intact."""
import json
import numpy as np
import torch
from fy3c_long_gap import D, load, save, table, transfer, interval, groups, TAUS
from run_fy3c_cnn_moderntcn import CNNModernTCN
from run_fy3c_spatiotemporal_pilot import InMemoryThermalGuard

SEEDS=[20261026,20261027,20261028]
BATCH=256
LR=.001
DEV='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
guard=InMemoryThermalGuard() if DEV=='cuda' else lambda:None
MODES=['direct','residual']


def pack(data,tau):
    pieces=[]
    for z in data:
        mask=z['score']
        mat=np.zeros((*mask.shape,3),dtype=np.float32)
        mat[mask]=np.column_stack([z['y'],transfer(z,tau),z['g']>=7])
        x=torch.as_tensor(z['visible'],device=DEV)
        v=x.isfinite()
        x=torch.nan_to_num(x)
        m=x.sum((1,2))/v.sum((1,2)).clamp_min(1)
        pieces.append((x,v,m,torch.as_tensor(mat,device=DEV),torch.as_tensor(mask,device=DEV)))
    return tuple(torch.cat(col) for col in zip(*pieces))


def estimate(model,b,mode):
    x,v,m,mat,mask=b
    # Same per-window centering as CNNModernTCN. No additive mean in the residual.
    p=model(x/.14,v)*.14
    if mode=='residual':
        p=mat[:,:,1]+(p-m[:,None])
    return p[mask],mat[mask]


@torch.no_grad()
def evaluate(model,test,mode):
    model.eval()
    batches=[estimate(model,[a[i:i+BATCH] for a in test],mode) for i in range(0,len(test[0]),BATCH)]
    p,mat=(torch.cat(seq).cpu().numpy() for seq in zip(*batches))
    err=abs(p-mat[:,0])
    return p,float(err.mean()),float(err[mat[:,2]>0].mean())


def train(data,val,seed,mode,n_epochs,tag,tau):
    torch.manual_seed(seed)
    model=CNNModernTCN(5).to(DEV)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    rng=np.random.default_rng(seed)
    history=[]
    stem=f'{tag}_{mode}_{seed}'
    for epoch in range(1,n_epochs+1):
        model.train()
        total=0.
        count=0
        order=rng.permutation(len(data[0]))
        for i in range(0,len(order),BATCH):
            guard()
            ids=torch.as_tensor(order[i:i+BATCH],device=DEV)
            p,mat=estimate(model,[a[ids] for a in data],mode)
            loss=((p-mat[:,0])/.14).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.detach()*len(p)
            count+=len(p)
        item=dict(epoch=epoch,train_mse=float(total/count)*.14**2)
        if tag=='select' or epoch==n_epochs:
            _,item['validation_mae'],item['validation_long_mae']=evaluate(model,val,mode)
        history.append(item)
        save(stem+'.json',history)
    torch.save(dict(state_dict=model.state_dict(),seed=seed,mode=mode,epoch=n_epochs,
                    tau=tau,scale=.14),D/(stem+'.pt'))
    print(stem,history[-1],flush=True)
    return model,history


def summary(z,preds,scene,tau):
    y=z['y']
    simple=abs(transfer(z,tau)-y)
    base=abs(z['base']-y)
    rows=[]
    subsets=dict(groups(z)) if scene=='2018' else {'all':np.ones(len(y),bool)}
    for group,j in subsets.items():
        if group not in ['all','long','14+','long_seen','long_none','long_empty','long_other_day']:
            continue
        row=dict(scene=scene,group=group,n=int(j.sum()),base=base[j].mean(),simple=simple[j].mean())
        for mode in MODES:
            errs=[]
            for seed in SEEDS:
                err=abs(preds[f'{mode}_{seed}'][j]-y[j])
                row[f'{mode}_{seed}']=err.mean()
                errs.append(err)
            avg=np.mean(errs,axis=0)
            row[mode]=avg.mean()
            for label,ref in [('simple',simple),('base',base)]:
                row[f'{mode}_{label}_lo'],row[f'{mode}_{label}_hi']=interval(avg-ref[j],z['idx'][j,1])
        rows.append(row)
    return rows


def run():
    save('stage3.json',dict(status='running',batch=BATCH,lr=LR,seeds=SEEDS))
    pool=[load(y) for y in range(2014,2018)]
    settings=json.loads((D/'transfer.json').read_text())
    init_tau=TAUS[np.argmin(np.sum(settings['absolute_sums'][:3],axis=0))]
    train_set=pack(pool[:3],init_tau)
    val=pack(pool[3:],init_tau)
    losses=[]
    for mode in MODES:
        _,hist=train(train_set,val,SEEDS[0],mode,16,'select',init_tau)
        losses.append([h['validation_long_mae'] for h in hist])
    epochs=int(np.argmin(np.mean(losses,axis=0)))+1
    tau=settings['tau']
    print('shared epochs',epochs,'tau',tau,flush=True)
    data=pack(pool,tau)
    scenes={k:load(k) for k in ['2018','patch_gap7','patch_gap14','center_gap14']}
    tests={k:pack([v],tau) for k,v in scenes.items()}
    preds={k:dict(idx=z['idx'],simple=transfer(z,tau),base=z['base'],truth=z['y']) for k,z in scenes.items()}
    for seed in SEEDS:
        for mode in MODES:
            net,_=train(data,tests['2018'],seed,mode,epochs,'fit',tau)
            for k,t in tests.items():
                preds[k][f'{mode}_{seed}']=evaluate(net,t,mode)[0]
    rows=[]
    for k,z in scenes.items():
        np.savez_compressed(D/('pred_'+k+'.npz'),**preds[k])
        rows.extend(summary(z,preds[k],k,tau))
    table('paired.csv',rows)
    print(rows[:2],flush=True)
    save('stage3.json',dict(status='complete',seeds=SEEDS,epochs=epochs,batch=BATCH,lr=LR,
        tau=tau,initial_tau=init_tau,train_years=[2014,2015,2016,2017],loss='MSE',selection='2017 long MAE averaged over both arms',
        optimizer='Adam',max_selection_epochs=16,train_windows=len(data[0]),scale=.14,mask='one fixed transplant per target'))


if __name__=='__main__':
    run()
