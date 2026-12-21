"""B1/B2: short-window evaluation and extended temporal contexts. No regional training."""
from fy3c_ab_windows import *
from fy3c_neighbor_weights import encode,Blend
from train_fy3c_scale import DEVICE
from fy3c_benchmark_models import ImputeFormerModel,T1,architecture_settings,SimpleNamespace
import torch
from torch import nn
import time,subprocess
torch.set_num_threads(2)
SEEDS=[20261026,20261027,20261028]
OLD=OUT.parent/'fy3c_long_gap/run_20261214_strategy_v1/details'
if DEVICE=='cuda':
    torch.cuda.set_per_process_memory_fraction(.46)
last=0.
def guard():
    global last
    if DEVICE!='cuda' or time.monotonic()-last<2:
        return
    def temp():
        return int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],
                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=8).strip())
    if temp()>=70:
        while temp()>60:
            time.sleep(12)
    last=time.monotonic()

def composite(x):
    ok=x>=0
    return np.where(ok.any(-1),np.maximum(x,0).sum(-1)/np.maximum(1,ok.sum(-1))*.001,np.nan).astype('f')

@torch.no_grad()
def prior(x):
    preds=[]
    for seed in SEEDS:
        m=Blend()
        state=torch.load(OLD/f'blend_{seed}.pt',map_location='cpu',weights_only=True)
        m.load_state_dict(state['state_dict'])
        preds.append(m.eval())
    out=[]
    for start in range(0,len(x),256):
        z=torch.from_numpy(encode(composite(x[start:start+256,30:61])))
        out.append(torch.stack([z[:,:,23],z[:,:,23]+z[:,:,18],torch.stack([m(z) for m in preds]).mean(0)],2).numpy())
    return np.concatenate(out)

def prepare(y,k,stress=0):
    raw,x,score,meta=view(y,k)
    if stress:
        x=raw.copy()
        if stress=='center':
            x[:,30:60,12]=-1
        else:
            x[:,30:60]=-1
        score=np.zeros_like(score)
        score[:,30:60]=(raw[:,30:60,12]>=0).any(-1)
        keep=(x[:,15:76,12]>=0).any(2).sum(1)>=5
        keep&=(x[:,30:61,12]>=0).any(2).sum(1)>=1
        keep&=score.any(1)
        raw,x,score,meta=[a[keep] for a in [raw,x,score,meta]]
    truth=composite(raw[:,30:61,12])
    mask=score[:,30:61]
    assert not (x[:,30:61,12][mask]>=0).any()
    obs=(x[:,30:61,12]>=0).any(-1)
    t=np.arange(31)
    gap=np.maximum(0,np.minimum.accumulate(np.where(obs,t,31)[:,::-1],1)[:,::-1]-np.maximum.accumulate(np.where(obs,t,-1),1)-1)
    label=np.stack((np.nan_to_num(truth),mask,gap),2).astype('f')
    return x,prior(x),label,meta

def tensor(data):
    return [torch.from_numpy(q) for q in data[:3]]

def epochdata(k):
    tag=B/f'view{k%4}.npz'
    if not tag.exists():
        z=[prepare(y,k) for y in range(2014,2018)]
        np.savez(tag,**{str(i):np.concatenate(a) for i,a in enumerate(zip(*z)) if i<3})
    with np.load(tag) as h:
        return tensor([h[str(i)] for i in range(3)])


class Model(nn.Module):
    def __init__(self,mode,add,days,back):
        super().__init__()
        self.mode,self.add,self.days,self.back=mode,add,days,back
        if back=='T1':
            cfg=architecture_settings('t1',16)
            cfg.update(n_blocks=[1,1],seq_len=days,pred_len=days)
            self.net=T1(SimpleNamespace(**cfg))
            self.param=nn.Parameter(torch.tensor(.01))
            self.extra=nn.Linear(7,1,bias=False)
        else:
            self.net=ImputeFormerModel(num_nodes=25,input_dim=6,output_dim=1,input_embedding_dim=16,
                 learnable_embedding_dim=16,windows=days,dim_proj=8,feed_forward_dim=64,num_layers=1)
            self.orbits=nn.ModuleList([nn.Sequential(nn.Linear(2,8),nn.GELU(),nn.Linear(8,16)) for _ in range(2)])
            self.delta=nn.Linear(2,16,bias=False)
            self.net.readout[-1].weight.data.zero_()
            self.net.readout[-1].bias.data.zero_()
        self.register_buffer('distance',torch.tensor([np.hypot(i//5-2,i%5-2) for i in range(25)],dtype=torch.float32))
        self.spatial=nn.Linear(4,1)
    def forward(self,raw,base):
        n=self.days
        xx=raw[:,(91-n)//2:(91+n)//2]
        v=xx>=0
        ok=v.any(-1)
        y=(xx.float()*.001-.21)/.14*v
        c=y.sum(-1)/v.sum(-1).clamp_min(1)
        a,b=v.unbind(-1)
        left=torch.arange(n,device=c.device)[None,:,None]
        l=torch.where(ok,left,-1).cummax(1).values
        r=torch.where(ok,left,n).flip(1).cummin(1).values.flip(1)
        dt=torch.stack([torch.where(l<0,n,left-l),torch.where(r==n,n,r-left)],-1).float()/n
        pair=ok&ok[:,:,12:13]
        count=pair.sum(1,keepdim=True)
        diff=(c-c[:,:,12:13])*pair
        off=diff.sum(1,keepdim=True)/count.clamp_min(1)
        sd=(((diff-off)*pair).square().sum(1,keepdim=True)/count.clamp_min(1)+.0001).sqrt()
        features=torch.stack([count/n,self.distance.view(1,1,-1).expand_as(sd)/3,sd,off.abs()],-1)
        # An adaptive neighbor estimate, based only on joint visible dates.
        att=self.spatial(features*features.new_tensor([1.,float(self.add>=3),float(self.add>=4),float(self.add>=4)])).squeeze(-1)
        gate=ok&(count>=2)&(self.distance>0)
        att=torch.softmax(torch.where(gate,att,-1e4),2)*gate
        borrow=((c-off)*att).sum(2)
        if self.back=='T1':
            z=torch.stack([c,y[...,0],y[...,1],a.float(),b.float(),dt[...,0],dt[...,1]],-1)
            if self.mode==1:
                z[...,1:5]=0
            if self.mode==2:
                z[...,1:3]=0
            if self.add==0:
                z[...,5:]=0
            enriched=c+self.extra(z).squeeze(-1)*ok
            latent=self.net(enriched,mask=ok)[:,:,12]
            q=self.param*latent
        else:
            net=self.net
            arr=torch.stack([c,ok.float(),a.float(),b.float(),y[...,0],y[...,1]],-1)
            if self.mode==1:
                arr[...,2:]=0
            if self.mode==2:
                arr[...,4:]=0
            if self.mode==3:
                arr[...,:2]=0
            if self.mode==4:
                h=sum(layer(torch.stack([y[...,i],v[...,i].float()],-1))*v[...,i,None] for i,layer in enumerate(self.orbits))
            else:
                h=net.input_proj(arr)
            if self.add>=1:
                h=h+self.delta(dt)
            h=torch.cat([h,net.learnable_embedding.unsqueeze(0).expand(len(xx),-1,-1,-1)],-1).transpose(1,2)
            for t,s in zip(net.attn_layers_t,net.attn_layers_s):
                h=t(h)
                if self.add>=5:
                    center=h[:,12]+(h.transpose(1,2)*att[...,None]).sum(2)
                    h=torch.cat([h[:,:12],center[:,None],h[:,13:]],dim=1)
                h=s(h,net.learnable_embedding,dim=1)
            q=.04*net.readout(h[:,12]).squeeze(-1)
        begin=(n-31)//2
        sl=slice(begin,begin+31)
        result=base[:,:,2]+q[:,sl]
        if self.add>=2:
            candidate=borrow[:,sl]*.14+.21
            result=result+.1*(candidate-base[:,:,2])*gate[:,sl].any(2)
        return result


def model_for(tag):
    arch,m,a,n=tag.split('_')
    return Model(int(m),int(a),int(n),arch).to(DEVICE)


@torch.no_grad()
def predict(net,dev):
    net.eval()
    out=[]
    for k in range(0,len(dev[0]),64):
        guard()
        x,b=(a[k:k+64].to(DEVICE) for a in dev[:2])
        out.append(net(x,b).cpu().numpy())
    return np.concatenate(out)

def train(tag,dev,seed=SEEDS[0]):
    name=tag+'_'+str(seed)
    fn=B/(name+'.json')
    if fn.exists():
        return json.loads(fn.read_text())
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=model_for(tag)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.0001)
    labels=dev[2].numpy()
    mask=labels[:,:,1]>0
    long=mask&(labels[:,:,2]>=7)
    best=1
    curve=[]
    batch=96
    for e in range(1,9):
        if e in (5,7):
            for p in opt.param_groups:
                p['lr']*=.5
        data=epochdata(e-1)
        order=rng.permutation(len(data[0]))
        total=den=0
        for start in range(0,len(order),batch):
            guard()
            idx=order[start:start+batch]
            x,b,label=[v[idx].to(DEVICE) for v in data]
            net.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=DEVICE=='cuda' and torch.cuda.is_bf16_supported()):
                est=net(x,b)
            w=label[:,:,1]*(1+(label[:,:,2]>=7).float())
            loss=(nn.functional.smooth_l1_loss(est,label[:,:,0],beta=.004,reduction='none')*w).sum()/w.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.detach()*w.sum()
            den+=w.sum()
            if (e==1 and start in (9*batch,49*batch)) or start+batch>=len(order):
                y=predict(net,dev)
                ae=abs(y-labels[:,:,0])
                val=float(ae[long].mean())
                curve.append(dict(epoch=e,step=start//batch+1,loss=float(total/den),val_long=val,val_mae=float(ae[mask].mean())))
                if val<best:
                    best=val
                    record=curve[-1]
                    torch.save(net.state_dict(),B/(name+'.pt'))
                    np.save(B/(name+'.npy'),y)
        js(B/(name+'_curve.json'),curve)
        if e-record['epoch']>=3:
            break
    result=dict(tag=tag,seed=seed,stop=e,**record)
    js(fn,result)
    print(name,round(best,7),e,flush=True)
    return result

def run():
    js(B/'config.json',dict(seeds=SEEDS,training='2014-17',dev=2018,held=2019,windows=20000,epochs=8,
       batch=96,patience=3,base='frozen 31 day Blend three seed mean',method='AdamW .0008, Smooth L1 beta .004, double weight for >=7 days',
       selection='lowest dev long MAE, then freeze without held scores',tiling='30x30 held with buffer',
       threshold='2% paired improvement over MLP, CI excludes 0 and overall non-inferior by point estimate'))
    dev=tensor(prepare(2018,0))
    arms=[train(f'IF_{i}_0_31',dev) for i in range(1,5)]
    mode=min(arms,key=lambda r:r['val_long'])['tag'].split('_')[1]
    stages=[train(f'IF_{mode}_{i}_31',dev) for i in range(6)]
    add=min(stages,key=lambda r:r['val_long'])['tag'].split('_')[2]
    sizes=[train(f'IF_{mode}_{add}_{n}',dev) for n in [31,61,91]]
    verify=[train(f'T1_{mode}_{i}_31',dev) for i in sorted(set([0,5,int(add)]))]
    top=min(sizes+verify,key=lambda r:r['val_long'])
    js(B/'frozen.json',dict(arms=arms,stages=stages,sizes=sizes,verify=verify,winner=top))
    for seed in SEEDS[1:]:
        train(top['tag'],dev,seed)
    js(B/'status.json',dict(state='trained',winner=top))
if __name__=='__main__':
    run()
