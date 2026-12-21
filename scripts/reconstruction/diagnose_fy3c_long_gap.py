"""Stage 2. Checkpoint ablations, linear probes and correction diagnostics."""
import json
import numpy as np
import torch
from fy3c_long_gap import D, S, CFG, OLD, load, old, table, save, compare, bounds
from fy3c_benchmark_protocol import PATCHES,REFERENCE,training_remove,masked
from run_fy3c_cnn_moderntcn import CNNModernTCN,tensor_input

torch.set_num_threads(2)
CK=OLD/'cnn_0_seed20261026'


def stats(x,v):
    n=v.sum((1,2),keepdim=True).clamp_min(1)
    m=torch.where(v,x,0.).sum((1,2),keepdim=True)/n
    s=(torch.where(v,x-m,0.).square().sum((1,2),keepdim=True)/n+1e-5).sqrt().clamp_min(.1)
    return m,s


@torch.no_grad()
def probe(net,z,mode='original',fixed=False):
    data=[]
    for start in range(0,len(z['y']),256):
        sl=slice(start,start+256)
        x,v=tensor_input(z['visible'][z['i'][sl]],CFG['mean'],CFG['std'],'cpu')
        t=torch.as_tensor(z['t'][sl])
        orig=stats(x,v)
        today=torch.arange(31)[None,:]==t[:,None]
        if mode!='original':
            v=v.clone()
            idx=today if mode=='today' else ~today
            v[idx[:,:,None] & (torch.arange(25)!=12)]=False
        current=stats(x,v)
        m,s=orig if fixed else current
        img=torch.stack((torch.where(v,(x-m)/s,0.),v.float()),2).reshape(-1,2,5,5)
        spatial=net.spatial(img)[:,:,2,2].reshape(len(t),31,8)
        temporal=net.temporal(spatial.transpose(1,2),mask=None)
        rows=torch.arange(len(t))
        f=temporal[rows,t]
        pred=(net.readout(f).flatten()*s.flatten()+m.flatten())*CFG['std']+CFG['mean']
        data.append(torch.column_stack([pred,spatial[rows,t]*s.flatten()[:,None]*CFG['std'],
                                        f*s.flatten()[:,None]*CFG['std'],
                                        *[(a-b).abs().flatten()*CFG['std'] for a,b in zip(current,orig)]]).numpy())
    return np.concatenate(data)


def corrections(z,preds):
    rows=[]
    target=z['y']-z['lin']
    for group,j in [('long_seen',(z['g']>=7)&(z['seen']>0)),('long_none',(z['g']>=7)&(z['seen']==0)),
                    ('long_1_5',(z['g']>=7)&(z['seen']>0)&(z['seen']<=5)),
                    ('long_6_24',(z['g']>=7)&(z['seen']>5))]:
        for name,p in preds.items():
            dx=p-z['lin']
            same=dx*target>0
            err=abs(p-z['y'])
            nonzero=(dx!=0)&(target!=0)
            row=dict(group=group,method=name,n=j.sum(),mae=err[j].mean(),zeros=(j&~nonzero).sum())
            for key,k in dict(wrong=dx*target<0,small=same&(abs(dx)<abs(target)),
                               large=same&(abs(dx)>abs(target)),zero=~nonzero,exact=same&(abs(dx)==abs(target))).items():
                row[key]=(j&k).sum()
                row[key+'_contribution']=err[j&k].sum()/j.sum()
            rows.append(row)
    table('corrections.csv',rows)
    print(rows[:2])


def recipe_check():
    with old('fixed_protocol') as f,np.load(PATCHES) as p,np.load(REFERENCE) as ref:
        x=np.concatenate([p[f'patch_{y}'][np.isin(ref[f'pixels_{y}'],f['train_ids'])] for y in range(2014,2018)])
    rng=np.random.default_rng(20261026+3000)
    rows=[]
    for epoch in range(1,41):
        truth=x[rng.permutation(len(x))]
        rm=training_remove(truth,rng,CFG['masks'])
        visible,score=masked(truth,rm)
        l,r=bounds(visible)
        rows.append(dict(epoch=epoch,targets=score.sum(),long=((r-l-1>=7)&score).sum(),
                         patch=(rm.all(2)&score).sum(),none=(~np.isfinite(visible).any(2)&score).sum()))
    table('training_mask_replay.csv',rows)
    epochs=json.loads((CK/'epochs.json').read_text())
    return dict(replayed_targets=sum(r['targets'] for r in rows),
                long_fraction=sum(r['long'] for r in rows)/sum(r['targets'] for r in rows),
                patch_fraction=sum(r['patch'] for r in rows)/sum(r['targets'] for r in rows),
                best={s:min(epochs,key=lambda e:e['scenes'][s]['mae'])['epoch'] for s in epochs[0]['scenes']})


def run():
    state=torch.load(CK/'best_model.pt',map_location='cpu',weights_only=True)
    net=CNNModernTCN(5).eval()
    net.load_state_dict({k.removeprefix('model.'):v for k,v in state['state_dict'].items()})
    z=load(2018)
    feat=probe(net,z)
    with old('checkpoint_fp32') as f,old('checkpoint_ablation') as ab:
        for ar in [f,ab]:
            np.testing.assert_array_equal(z['idx'],ar[S+'_score_index'])
        p={k:f[k+'_'+S] for k in ('cnn','t1','imputeformer','helix')}
        p.update({k:ab['cnn_'+S+'_'+k] for k in ('removed','shuffled')})
    mx=abs(feat[:,0]-p['cnn']).max()
    print('max difference',mx,flush=True)
    np.testing.assert_allclose(feat[:,0],p['cnn'],atol=2e-5,rtol=0)
    shifts={}
    for mode in ('today','other'):
        for fixed in (False,True):
            changed=probe(net,z,mode,fixed)
            p[mode+('_fixed' if fixed else '')]=changed[:,0]
            if not fixed:
                shifts[mode]=changed[z['g']>=7,-2:].mean(0)
    np.savez_compressed(D/'ablations.npz',idx=z['idx'],**p)
    rows=compare(z,p,True)
    table('ablations.csv',rows)
    for row in rows[3:]:
        print({k:round(float(v),6) if k!='group' else v for k,v in row.items() if '_' not in k or k.endswith('fixed')})
    corrections(z,dict(base=z['base'],cnn=p['cnn']))
    train=[]
    for year in range(2014,2018):
        tr=load(year)
        good=tr['u']>0
        train.append(np.column_stack((probe(net,tr)[good],tr['an'][good])))
    data=np.concatenate(train)
    j=(z['g']>=7)&(z['u']>0)
    probes={}
    for key,cols in [('spatial',slice(1,9)),('temporal',slice(9,17))]:
        coef=np.linalg.lstsq(np.c_[data[:,cols],np.ones(len(data))],data[:,-1],rcond=None)[0]
        pred=np.c_[feat[j,cols],np.ones(j.sum())]@coef
        probes[key]=abs(pred-z['an'][j]).mean()
    probes['zero']=abs(z['an'][j]).mean()
    print('probes',probes,flush=True)
    info=dict(validation=probes,shifts=shifts,max_prediction_difference=mx,training=recipe_check(),status='complete')
    print(info)
    save('stage2.json',info)


if __name__=='__main__':
    run()
