"""Mixed-masking ablation and an explicit 2D CNN + official ModernTCN pilot.

Uses only FY VSM and its observed mask. No hardware telemetry is persisted.
Checkpoints selected by predeclared 2018 multi-scene macro MAE, never 2019.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from fy3c_moderntcn_training import architecture
from official_moderntcn.model import ModernTCN
from run_fy3c_spatiotemporal_pilot import (
    CenterModernTCN, InMemoryThermalGuard, PATCH_3, DEFAULT_REFERENCE,
    DEFAULT_DATA_ROOT, PROJECT_ROOT, discover_files, orbit_composite,
)
from run_fy3c_saits_pilot import linear_interpolation

PRIOR = PROJECT_ROOT / "archive/01_早期模型实验/fy3c_spatiotemporal_pilot/run_20261111_v1"
DIAGNOSTICS = PROJECT_ROOT / "outputs/diagnostics/fy3c_missing_morphology/2016"
MODES = ("center_random", "center_block", "patch_block", "stripe_block")
SCENES = ("center_random", "center_gap7", "center_gap14", "patch_random", "patch_gap7", "patch_gap14", "stripe_gap7")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def write_rows(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def tensor_input(x, mean, std, device):
    visible=np.isfinite(x)
    values=np.where(visible,(x-mean)/std,0).astype(np.float32)
    return torch.from_numpy(values).to(device),torch.from_numpy(visible).to(device)


class MixedChannelModel(nn.Module):
    """Unchanged nine-channel prior architecture, with new training protocol."""
    def __init__(self):
        super().__init__()
        self.net=CenterModernTCN(9,31)

    def forward(self,values,visible):
        return self.net(values,visible)[:,:,4]


class CNNModernTCN(nn.Module):
    """Per-day, explicit 3x3 convolutions -> 8 latent series -> ModernTCN.

    Missing values are zeroed after visible-only normalization; mask is the
    second image channel. Output is in the same global-normalized VSM units.
    Shared per-window scalar normalization avoids dividing empty latent masks.
    This tests the package of CNN encoding + explicit mask encoding; it is not
    a parameter-matched geometry-only ablation.
    """
    def __init__(self, patch_side=3):
        super().__init__()
        if patch_side not in (3, 5):
            raise ValueError("CNN patch side must be 3 or 5")
        self.patch_side = patch_side
        self.spatial=nn.Sequential(nn.Conv2d(2,16,3,padding=1),nn.GELU(),
                                   nn.Conv2d(16,8,3,padding=1),nn.GELU())
        config=architecture(31)
        config.update(nvars=8,c_in=8,revin=False)
        self.temporal=ModernTCN(**config)
        self.readout=nn.Linear(8,1)

    def forward(self,values,visible):
        b,t,c=values.shape
        side = self.patch_side
        if c != side * side:
            raise ValueError("Unexpected CNN input grid")
        safe=torch.where(visible,values,torch.zeros_like(values))
        count=visible.sum(dim=(1,2),keepdim=True).clamp_min(1)
        mean=(safe.sum(dim=(1,2),keepdim=True)/count).detach()
        centered=torch.where(visible,safe-mean,torch.zeros_like(values))
        scale=((centered.square().sum(dim=(1,2),keepdim=True)/count)+1e-5).sqrt().detach()
        scale=scale.clamp_min(0.1)
        image=torch.stack((centered/scale,visible.to(values.dtype)),dim=2).reshape(b*t,2,side,side)
        center = side // 2
        features=self.spatial(image)[:,:,center,center].reshape(b,t,8)
        features=self.temporal(features.transpose(1,2),mask=None)
        return self.readout(features).squeeze(-1)*scale[:,0,:]+mean[:,0,:]


def make_model(name):
    if name == "channel_mixed":
        return MixedChannelModel()
    if name == "cnn_mixed":
        return CNNModernTCN()
    raise ValueError(name)


def stripe_channels(rng, width=1):
    """A row or column crossing the center; includes the center channel."""
    rr,cc=np.indices((3,3))
    if rng.integers(2):
        chosen=np.abs(rr-1) < width
    else:
        chosen=np.abs(cc-1) < width
    return np.flatnonzero(chosen.ravel())


def training_masks(truth,rng,probabilities,lengths,length_probabilities):
    x=truth.copy()
    hidden=np.zeros(truth.shape[:2],bool)
    used=[]
    for i in range(len(truth)):
        valid=np.flatnonzero(np.isfinite(truth[i,:,4]))
        if not len(valid):
            used.append("no_center_labels");continue
        mode=int(rng.choice(4,p=probabilities));used.append(MODES[mode])
        if mode == 0:
            k=min(max(1,round(.2*len(valid))),max(1,len(valid)-1))
            chosen=rng.choice(valid,k,replace=False)
            x[i,chosen,4]=np.nan
        else:
            length=int(rng.choice(lengths,p=length_probabilities))
            anchor=int(rng.choice(valid))
            start=int(np.clip(anchor-rng.integers(length),0,31-length))
            chosen=np.arange(start,start+length)
            channels=np.array([4]) if mode == 1 else np.arange(9) if mode == 2 else stripe_channels(rng)
            x[i][np.ix_(chosen,channels)]=np.nan
        hidden[i]=np.isfinite(truth[i,:,4]) & ~np.isfinite(x[i,:,4])
    return x,hidden,used


def evaluation_input(patches,random_mask,scene):
    x=patches.copy()
    hide=np.zeros(patches.shape[:2],bool)
    if scene.endswith("random"):
        hide=random_mask.copy()
        if scene.startswith("patch"):
            x[hide]=np.nan
        else:
            x[:,:,4][hide]=np.nan
    else:
        length=int(scene.split("gap")[1]);start=(31-length)//2
        hide[:,start:start+length]=np.isfinite(patches[:,start:start+length,4])
        if scene.startswith("patch"):
            x[:,start:start+length,:]=np.nan
        elif scene.startswith("stripe"):
            rng=np.random.default_rng(20261113)
            for i in range(len(x)):
                x[i][np.ix_(np.arange(start,start+length),stripe_channels(rng))]=np.nan
        else:
            x[:,start:start+length,4]=np.nan
    assert np.all(np.isfinite(patches[:,:,4][hide]))
    assert np.all(~np.isfinite(x[:,:,4][hide]))
    return x,hide


def predict(model,x,mean,std,device,guard=None,batch=128):
    model.eval();out=[]
    with torch.no_grad():
        for offset in range(0,len(x),batch):
            if guard:
                guard()
            values,visible=tensor_input(x[offset:offset+batch],mean,std,device)
            pred=model(values,visible).cpu().numpy()*std+mean
            if not np.isfinite(pred).all():
                raise FloatingPointError("Nonfinite model prediction")
            out.append(pred)
    return np.concatenate(out)


def errors(pred,truth,mask):
    error=pred[mask].astype(np.float64)-truth[mask].astype(np.float64)
    if not len(error):
        return dict(n=0,mae=None,rmse=None,bias=None)
    if not np.isfinite(error).all():
        raise FloatingPointError("Invalid scored predictions")
    return dict(n=len(error),mae=float(np.abs(error).mean()),rmse=float(np.sqrt(np.mean(error**2))),bias=float(error.mean()))


def baselines(x,mean):
    linear=linear_interpolation(x[:,:,4:5])[:,:,0]
    no_center=~np.isfinite(linear)
    linear[no_center]=mean
    neighbor=x.copy();neighbor[:,:,4]=np.nan
    count=np.isfinite(neighbor).sum(axis=2)
    simple=np.divide(np.nansum(neighbor,axis=2),count,out=linear.copy(),where=count>0)
    return linear,simple,count,no_center


def fit(name,seed,train,validation,mean,std,config,details,device,guard):
    folder=details/f"{name}_seed{seed}";folder.mkdir(exist_ok=True)
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if (folder/"complete.json").exists():
        old=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
        if old["signature"] != signature:
            raise ValueError("Completed checkpoint configuration mismatch")
        return old
    torch.manual_seed(seed);np.random.seed(seed)
    model=make_model(name).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=config["learning_rate"])
    rng=np.random.default_rng(seed+3000)
    best=float("inf");stale=0;history=[];counts={k:0 for k in MODES}
    for epoch in range(1,config["max_epochs"]+1):
        model.train();order=rng.permutation(len(train));loss_sum=0.;n_target=0
        for start in range(0,len(order),config["batch_size"]):
            guard()
            truth=train[order[start:start+config["batch_size"]]]
            x,hidden,modes=training_masks(truth,rng,config["mask_probabilities"],config["gap_lengths"],config["gap_probabilities"])
            for mode in modes:
                if mode in counts:
                    counts[mode]+=1
            values,visible=tensor_input(x,mean,std,device)
            y=torch.from_numpy(np.nan_to_num((truth[:,:,4]-mean)/std).astype(np.float32)).to(device)
            target=torch.from_numpy(hidden).to(device)
            if not target.any():
                continue
            pred=model(values,visible)
            loss=(pred[target]-y[target]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss {name} {epoch}")
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            n=int(hidden.sum());loss_sum+=float(loss.detach())*n;n_target+=n
        scores={}
        for scene,(x,truth,hide) in validation.items():
            pred=predict(model,x,mean,std,device,guard)
            scores[scene]=errors(pred,truth,hide)["mae"]
        val=float(np.mean(list(scores.values())))
        improved=val<best
        if improved:
            best=val;stale=0;best_epoch=epoch
            torch.save(dict(state_dict=model.state_dict(),model=name,epoch=epoch,seed=seed,config=config,mean=mean,std=std),folder/"best_model.pt")
        else:
            stale+=1
        row=dict(epoch=epoch,train_mse=loss_sum/max(1,n_target),validation_macro_mae=val,best_epoch=best_epoch,**scores)
        history.append(row);write_rows(folder/"epoch_metrics.csv",history)
        dump(details.parent/"run_status.json",dict(stage="training",model=name,seed=seed,epoch=epoch,best_epoch=best_epoch,best_validation_macro_mae=best))
        print(f"{name} seed={seed} epoch={epoch:02d} train_MSE={row['train_mse']:.5f} val_macro_MAE={val:.5f} best={best_epoch}",flush=True)
        if stale>=config["patience"]:
            break
    info=dict(model=name,seed=seed,epochs=epoch,best_epoch=best_epoch,best_validation_macro_mae=best,
              parameters=sum(p.numel() for p in model.parameters()),mask_counts=counts,signature=signature)
    dump(folder/"complete.json",info)
    del model,optimizer;gc.collect();torch.cuda.empty_cache()
    return info


def load_model(details,name,seed,device):
    check=torch.load(details/f"{name}_seed{seed}/best_model.pt",map_location="cpu",weights_only=False)
    model=make_model(name).to(device);model.load_state_dict(check["state_dict"])
    return model.eval()


def evaluate(data,patches,details,seeds,mean,std,device,guard):
    rows=[];arrays={};groups=[]
    for year in (2018,2019):
        truth=patches[f"patch_{year}"][:,:,PATCH_3][:,:,4]
        patch=patches[f"patch_{year}"][:,:,PATCH_3]
        for scene in SCENES:
            x,hide=evaluation_input(patch,data[f"random_mask_{year}"][:,:,0],scene)
            linear,simple,count,no_center=baselines(x,mean)
            key=f"{year}_{scene}"
            si,di=np.where(hide)
            arrays[key+"_truth"]=truth[hide]
            arrays[key+"_pixel"]=data[f"pixels_{year}"][si]
            arrays[key+"_date"]=data[f"starts_{year}"][si]+di
            arrays[key+"_neighbor_count"]=count[hide]
            for name,pred in (("linear",linear),("neighbor",simple)):
                arrays[key+"_"+name]=pred[hide]
                rows.append(dict(year=year,scene=scene,method=name,seed=0,**errors(pred,truth,hide)))
            for name in ("channel_mixed","cnn_mixed","channel_random_prior"):
                predictions=[]
                for seed in seeds:
                    if name == "channel_random_prior":
                        checkpoint=torch.load(PRIOR/f"details/spatial_3x3_seed{seed}/best_model.pt",map_location="cpu",weights_only=False)
                        model=MixedChannelModel().to(device);model.net.load_state_dict(checkpoint["state_dict"])
                    else:
                        model=load_model(details,name,seed,device)
                    pred=predict(model,x,mean,std,device,guard)
                    predictions.append(pred[hide])
                    rows.append(dict(year=year,scene=scene,method=name,seed=seed,**errors(pred,truth,hide)))
                    for group,gmask in (("same_day_neighbor",count>0),("no_same_day_neighbor",count==0),("no_center_context",no_center)):
                        groups.append(dict(year=year,scene=scene,method=name,seed=seed,group=group,**errors(pred,truth,hide&gmask)))
                    del model
                arrays[key+"_"+name]=np.stack(predictions)
            print(f"Evaluation {year} {scene}: n={hide.sum()}, neighbor_support={np.mean(count[hide]>0):.1%}",flush=True)
    write_rows(details/"evaluation_all.csv",rows);write_rows(details/"evaluation_groups.csv",groups)
    np.savez_compressed(details/"paired_predictions.npz",**arrays)
    return rows


def regional_demo(data,details,core,files,mean,std,seeds,device,guard):
    """2019 July, 24x40 crop selected using 2016 coverage ONLY; no target truth."""
    domain_cache=np.load(DIAGNOSTICS/"details/observable_domain.npz")
    domain=domain_cache["domain"];days=domain_cache["valid_days"]
    # A fixed training-cohort location whose crop is dense in annual observable pixels.
    # No 2019 VSM or model error is inspected for region selection.
    candidates=[]
    for r,c in data["coords"]:
        r=int(r);c=int(c)
        if 13<=r<domain.shape[0]-13 and 21<=c<domain.shape[1]-21:
            sl=(slice(r-12,r+12),slice(c-20,c+20))
            if 80<=days[r,c]<=280:
                candidates.append((int(domain[sl].sum()),r,c))
    _,r,c=max(candidates)
    r0,r1,c0,c1=r-12,r+12,c-20,c+20
    target_start=date(2019,7,1);target_days=31
    dates=[target_start-timedelta(days=15)+timedelta(days=i) for i in range(61)]
    cube=np.full((61,26,42),np.nan,np.float32)
    present=np.zeros(61,bool)
    for i,current in enumerate(dates):
        if current in files:
            with h5py.File(files[current]) as h:
                cube[i]=orbit_composite(h)[r0-1:r1+1,c0-1:c1+1]
            present[i]=True
    local_domain=domain[r0:r1,c0:c1]
    # Fixed valid FY range in physical units, read from source metadata.
    with h5py.File(next(iter(files.values()))) as f:
        ds=f["VSM_A"];limits=np.asarray(ds.attrs["valid_range"],float).ravel()*float(np.asarray(ds.attrs["Slope"]).ravel()[0])+float(np.asarray(ds.attrs["Intercept"]).ravel()[0])
    original=cube[15:46,1:-1,1:-1].copy()
    final=np.full_like(original,np.nan);raw=np.full_like(original,np.nan)
    linear_maps=np.full_like(original,np.nan);support=np.zeros(original.shape,np.uint16)
    model=load_model(details,"cnn_mixed",seeds[0],device)
    for i in range(target_days):
        windows=np.stack([cube[i:i+31,1+dr:25+dr,1+dc:41+dc] for dr in (-1,0,1) for dc in (-1,0,1)],axis=-1)
        x=windows.transpose(1,2,0,3).reshape(-1,31,9)
        pred=predict(model,x,mean,std,device,guard)[:,15].reshape(24,40)
        linear,_,_,_=baselines(x,mean)
        linear_maps[i]=linear[:,15].reshape(24,40)
        total=np.isfinite(x).sum(axis=(1,2)).reshape(24,40)
        support[i]=total
        raw[i]=pred
        observed=np.isfinite(original[i]);fillable=local_domain & ~observed & (total>0)
        final[i][observed]=original[i][observed]
        final[i][fillable]=np.clip(pred[fillable],limits.min(),limits.max())
    del model
    flags=np.zeros(original.shape,np.uint8)
    flags[np.broadcast_to(local_domain,flags.shape)&~np.isfinite(original)]=3
    flags[np.isfinite(final)&~np.isfinite(original)]=2
    flags[np.isfinite(original)]=1
    np.testing.assert_array_equal(final[np.isfinite(original)],original[np.isfinite(original)])
    missing=np.broadcast_to(local_domain,flags.shape)&~np.isfinite(original)
    reconstructed=flags==2
    report=dict(year=2019,month=7,crop=[r0,r1,c0,c1],shape=list(original.shape),selection="2016 domain density; candidate centers from fixed training cohort; no 2019 target/error selection",
                domain_pixels=int(local_domain.sum()),observed_pixel_days=int(np.isfinite(original).sum()),natural_missing_pixel_days=int(missing.sum()),
                reconstructed_pixel_days=int(reconstructed.sum()),unsupported_pixel_days=int((flags==3).sum()),
                reconstruction_fraction=float(reconstructed.sum()/max(1,missing.sum())),
                raw_out_of_physical_range_fraction=float(np.mean((raw[reconstructed]<limits.min())|(raw[reconstructed]>limits.max()))),
                physical_limits=limits.tolist(),source_days=int(present.sum()),context_days=61,
                model_seed=seeds[0],uses_future_context=True,accuracy="No FY truth at natural gaps; no RMSE asserted.",
                flag_values={"0":"outside 2016 observable domain","1":"original observation","2":"CNN reconstruction clipped to metadata valid range","3":"no observation in full 31-day 3x3 context"})
    dump(details/"regional_demo_summary.json",report)
    np.savez_compressed(details/"regional_natural_gap_201907.npz",original=original,reconstructed=final,raw_prediction=raw,
                        linear_reference=linear_maps,source_flag=flags,context_support=support,domain=local_domain,
                        dates=np.asarray([str(target_start+timedelta(days=i)) for i in range(31)]),
                        rows=np.arange(r0,r1),cols=np.arange(c0,c1))
    return report


def build_config(args,data):
    morph=json.loads((DIAGNOSTICS/"details/summary.json").read_text(encoding="utf-8"))
    with (DIAGNOSTICS/"details/gap_lengths.csv").open(encoding="utf-8-sig") as f:
        gaps=list(csv.DictReader(f))
    # Sample length bins by missing-day mass (complete + censored); floor each
    # category so common short gaps are not lost. Long gaps capped at21 days.
    bins=((1,1),(2,3),(4,7),(8,14),(15,366))
    masses=[]
    for lo,hi in bins:
        masses.append(sum(int(r["days"])*(int(r["complete_runs"])+int(r["boundary_censored_runs"])) for r in gaps if lo<=int(r["days"])<=hi))
    weights=np.asarray(masses,float);weights=weights/weights.sum()*.75+.25/5
    lengths=[];prob=[]
    for (lo,hi),weight in zip(bins,weights):
        choices=list(range(lo,min(hi,21)+1));lengths.extend(choices);prob.extend([float(weight/len(choices))]*len(choices))
    reference=DEFAULT_REFERENCE/"prepared_data.npz"
    return dict(version=1,reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                prior=str(PRIOR),morphology_year=2016,mask_probabilities=morph["training_probabilities"],mask_modes=list(MODES),
                gap_lengths=lengths,gap_probabilities=prob,gap_bins=[list(x) for x in bins],gap_bin_probabilities=weights.tolist(),
                gap_note="Pixel-day-weighted run bins, including boundary-censored lower bounds; within-bin uniform, capped at21 days.",
                train_years=[2014,2015,2016,2017],validation_year=2018,evaluation_year=2019,
                train_windows=8000,validation_windows=2000,test_windows=2000,patch_side=3,window=31,
                seeds=args.seeds,max_epochs=args.max_epochs,patience=args.patience,batch_size=args.batch_size,learning_rate=.001,
                checkpoint_selection="2018 equal-scene macro MAE, seven frozen scenes",validation_scenes=list(SCENES),
                historical_control="Prior checkpoints retained for context; prior selected by random-only validation and cannot isolate masking alone.",
                architecture_note="CNN spatial encoder also explicitly encodes masks; not parameter-matched to the channel baseline.",
                test_note="2019 previously inspected; exploratory comparison, not fresh blind test.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=PROJECT_ROOT/"archive/01_早期模型实验/fy3c_cnn_moderntcn/run_20261113_v1")
    parser.add_argument("--seeds",type=int,nargs="+",default=[20261026,20261027,20261028])
    parser.add_argument("--max-epochs",type=int,default=60)
    parser.add_argument("--patience",type=int,default=10)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--report-only",action="store_true")
    args=parser.parse_args()
    details=args.output/"details";core=args.output/"core_results"
    details.mkdir(parents=True,exist_ok=True);core.mkdir(exist_ok=True)
    if args.report_only:
        from report_fy3c_cnn_moderntcn import report
        report(args.output);return
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable; refusing silent CPU training")
    torch.cuda.set_per_process_memory_fraction(.65)
    device=torch.device("cuda:0");guard=InMemoryThermalGuard()
    with np.load(DEFAULT_REFERENCE/"prepared_data.npz") as z:
        data={k:z[k] for k in z.files}
    with np.load(PRIOR/"details/neighborhood_windows.npz") as z:
        patches={k:z[k] for k in z.files}
    for year in range(2014,2020):
        np.testing.assert_allclose(patches[f"patch_{year}"][:,:,12],data[f"core_{year}"][:,:,0],rtol=0,atol=1e-6,equal_nan=True)
    config=build_config(args,data)
    config_path=details/"config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Existing run has a different configuration")
    dump(config_path,config)
    train=np.concatenate([patches[f"patch_{year}"][:,:,PATCH_3] for year in (2014,2015,2016,2017)])
    val=patches["patch_2018"][:,:,PATCH_3]
    validation={}
    for scene in SCENES:
        x,hide=evaluation_input(val,data["random_mask_2018"][:,:,0],scene)
        validation[scene]=(x,val[:,:,4],hide)
    mean,std=float(data["mean"]),float(data["std"])
    infos=[]
    for name in ("channel_mixed","cnn_mixed"):
        for seed in args.seeds:
            infos.append(fit(name,seed,train,validation,mean,std,config,details,device,guard))
    dump(details/"training_summary.json",infos)
    dump(args.output/"run_status.json",dict(stage="evaluation",checkpoints_frozen=True))
    evaluate(data,patches,details,args.seeds,mean,std,device,guard)
    dump(args.output/"run_status.json",dict(stage="regional_inference",checkpoints_frozen=True))
    regional_demo(data,details,core,discover_files(DEFAULT_DATA_ROOT),mean,std,args.seeds,device,guard)
    from report_fy3c_cnn_moderntcn import report
    report(args.output)
    dump(args.output/"run_status.json",dict(stage="complete",training_runs=len(infos)))
    print("Completed mixed-mask and explicit spatial pilot.",flush=True)


if __name__=="__main__":
    main()
