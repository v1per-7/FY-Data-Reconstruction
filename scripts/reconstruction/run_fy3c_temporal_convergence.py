"""Extend the original 31-day ModernTCN protocol with identical batch/RNG rules."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
import torch

from fy3c_moderntcn_training import ModernTCNPilot
from run_fy3c_spatiotemporal_pilot import DEFAULT_REFERENCE, InMemoryThermalGuard
from run_fy3c_saits_comparison import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=80)
    parser.add_argument("--patience",type=int,default=10)
    args=parser.parse_args()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/"completed.json").exists():
        print("Completed convergence check already exists; no training repeated",flush=True);return
    if (out/"epoch_metrics.csv").exists():
        raise FileExistsError("Partial convergence training exists; choose a new directory")
    with np.load(args.reference/"prepared_data.npz") as f:data={k:f[k] for k in f.files}
    seed=20261026
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.65,0)
    torch.backends.cudnn.benchmark=False
    train=np.concatenate([data[f"core_{y}"] for y in (2014,2015,2016,2017)])
    mean,std=float(data["mean"]),float(data["std"])
    truth=((data["core_2018"]-mean)/std).astype(np.float32)
    visible=truth.copy();visible[data["random_mask_2018"]]=np.nan
    write_json(out/"config.json",dict(seed=seed,max_epochs=args.epochs,patience=args.patience,
               batch_size=64,learning_rate=.001,train_years=[2014,2015,2016,2017],validation_year=2018,
               checkpoint_rule="fixed random-20% validation MAE",test_not_used=True,
               note="Original temporal adapter and sampling RNG; no telemetry written"))
    model=ModernTCNPilot(n_steps=31,saving_path=out/"checkpoints",seed=seed,epochs=args.epochs,
                         patience=args.patience,batch_size=64,batch_guard=InMemoryThermalGuard())
    model.normalization_mean,model.normalization_std=mean,std
    model.fit({"X":((train-mean)/std).astype(np.float32)},{"X":visible,"X_ori":truth})
    first20=min(r["val_mae_cm3_cm3"] for r in model.history[:20])
    best=min(r["val_mae_cm3_cm3"] for r in model.history)
    # reference is .../fy3c_saits_comparison/run_ID; parent.parent contains the archived runs.
    original=args.reference.parent.parent/"fy3c_moderntcn_baseline/run_20261109_v1/details/moderntcn_31d_random_seed20261026/epoch_metrics.csv"
    replay={}
    if original.exists():
        with original.open(encoding="utf-8-sig") as f:old=list(csv.DictReader(f))
        n=min(20,len(old),len(model.history))
        replay["first20_max_abs_validation_mae_difference"]=float(max(abs(float(old[i]["val_mae_cm3_cm3"])-model.history[i]["val_mae_cm3_cm3"]) for i in range(n)))
        replay["first20_max_abs_training_loss_difference"]=float(max(abs(float(old[i]["train_loss"])-model.history[i]["train_loss"]) for i in range(n)))
    write_json(out/"completed.json",dict(epochs_completed=len(model.history),best_epoch=model.best_epoch,
                best_validation_mae=best,best_validation_mae_first20=first20,
                relative_mae_change_after20=(best/first20-1)*100,**replay))
    print("CONVERGENCE CHECK COMPLETE",flush=True)


if __name__=="__main__":main()
