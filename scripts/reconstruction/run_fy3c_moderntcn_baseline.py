"""Paired pure-temporal ModernTCN baseline on the fixed FY-3C SAITS cohort."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from fy3c_moderntcn_training import ModernTCNPilot
from run_fy3c_saits_comparison import GPUGuard, SEEDS, Tee, hidden_masks, write_json
from run_fy3c_saits_pilot import PROJECT_ROOT, TRAIN_YEARS, linear_interpolation, metric_record, write_csv, log

DEFAULT_REFERENCE = PROJECT_ROOT / "archive/01_早期模型实验/fy3c_saits_comparison/run_20261102_v1"


def data_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_data(data):
    """Reject changed dates, synthetic truth or cross-year context before training."""
    years = np.asarray([int(x[:4]) for x in data["dates"]])
    if data["coords"].shape != (4096, 2):
        raise ValueError("Expected exactly the original 4096-pixel cohort")
    if not np.isfinite([data["mean"], data["std"]]).all() or data["std"] <= 0:
        raise ValueError("Invalid training-only normalization")
    for year in range(2014, 2020):
        core, full = data[f"core_{year}"], data[f"extended_{year}"]
        starts, pixels = data[f"starts_{year}"], data[f"pixels_{year}"]
        np.testing.assert_equal(core, full[:, 15:46])
        positions = starts[:, None] + np.arange(61) - 15
        in_split = (positions >= 0) & (positions < len(years))
        in_split &= years[positions.clip(0, len(years)-1)] == year
        if np.isfinite(full[..., 0][~in_split]).any():
            raise ValueError(f"Cross-year context leakage in {year}")
        actual = data["series"][starts[:, None]+np.arange(31), pixels[:, None]][..., None]
        np.testing.assert_equal(core, actual)
        if core.shape != (2000, 31, 1) or np.min(np.isfinite(core).sum((1, 2))) < 5:
            raise ValueError(f"Unexpected window eligibility in {year}")
    for year in (2018, 2019):
        mask = data[f"random_mask_{year}"]
        if mask.dtype != np.bool_ or (mask & ~np.isfinite(data[f"core_{year}"])).any():
            raise ValueError("Evaluation masks must hide original observations only")
    return dict(cohort_and_windows_verified=True, cross_year_context_verified=True,
                observation_only_targets_verified=True, split="2014-2017 / 2018 / 2019")


def evaluate(model, data, year, window, directory, prefix, seed, reference):
    core = data[f"core_{year}"]
    full = data[f"{'core' if window == 31 else 'extended'}_{year}"]
    mean, std = float(data["mean"]), float(data["std"])
    offset = (window-31)//2
    rows, arrays, audit = [], {}, []
    saits_scheme = "A" if window == 31 else "C"
    saits_path = reference / f"{saits_scheme}_{window}d_random_seed{seed}" / f"{prefix}_predictions.npz"
    with np.load(saits_path) as saits:
        for scenario, mask in hidden_masks(core, data[f"random_mask_{year}"]).items():
            x = full.copy()
            x[:, offset:offset+31][mask] = np.nan
            keep = mask.any(axis=(1, 2))
            prediction = np.full(core.shape, np.nan, np.float32)
            linear = np.full(core.shape, np.nan, np.float32)
            prediction[keep] = model.impute({"X": ((x[keep]-mean)/std).astype(np.float32)})[:, offset:offset+31]*std+mean
            linear[keep] = linear_interpolation(x[keep])[:, offset:offset+31]
            sample, day, _ = np.where(mask)
            pixels = data[f"pixels_{year}"][sample]
            dates = data[f"starts_{year}"][sample]+day
            np.testing.assert_equal(core[mask], saits[f"{scenario}_truth"])
            np.testing.assert_array_equal(pixels, saits[f"{scenario}_pixel"])
            np.testing.assert_array_equal(dates, saits[f"{scenario}_date_index"])
            np.testing.assert_allclose(linear[mask], saits[f"{scenario}_linear"], rtol=0, atol=1e-7)
            if not np.isfinite(prediction[mask]).all():
                raise FloatingPointError("Missing/nonfinite prediction at an evaluation target")
            audit.append(dict(scenario=scenario, n=int(mask.sum()), identical_to_saits=True))
            for method, values in [("ModernTCN", prediction), ("linear_interpolation", linear)]:
                rows.append(dict(split=year, window=window, seed=seed, group="all",
                                 **metric_record(scenario, method, values, core, mask)))
                for gid, group in enumerate(("low", "medium", "high")):
                    group_mask = mask & (data["observation_group"][data[f"pixels_{year}"]] == gid)[:, None, None]
                    rows.append(dict(split=year, window=window, seed=seed, group=group,
                                     **metric_record(scenario, method, values, core, group_mask)))
            for key, value in dict(truth=core[mask], moderntcn=prediction[mask], linear=linear[mask],
                                   pixel=pixels, date_index=dates,
                                   group=data["observation_group"][pixels]).items():
                arrays[f"{scenario}_{key}"] = value
            if scenario == "gap_7d":
                arrays.update(example_truth=core[:100], example_input=x[:100],
                              example_prediction=prediction[:100], example_linear=linear[:100],
                              example_mask=mask[:100], example_start=data[f"starts_{year}"][:100],
                              example_pixel=data[f"pixels_{year}"][:100])
    write_csv(directory/f"{prefix}_metrics.csv", rows)
    np.savez_compressed(directory/f"{prefix}_predictions.npz", **arrays)
    write_json(directory/f"{prefix}_pairing_audit.json", audit)
    return rows


def run_training(args, data, guard, directory, window, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mean, std = float(data["mean"]), float(data["std"])
    model = ModernTCNPilot(n_steps=window, saving_path=directory/"checkpoints", seed=seed,
                          epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, batch_guard=guard)
    model.normalization_mean, model.normalization_std = mean, std
    p = "core" if window == 31 else "extended"
    train = np.concatenate([data[f"{p}_{y}"] for y in TRAIN_YEARS])
    truth = ((data[f"{p}_2018"]-mean)/std).astype(np.float32)
    x = truth.copy()
    x[:, (window-31)//2:(window-31)//2+31][data["random_mask_2018"]] = np.nan
    write_json(directory/"run_config.json", dict(model="ModernTCN", window=window, seed=seed,
               architecture=model.architecture, epochs=args.epochs, patience=args.patience,
               batch_size=args.batch_size, optimizer="Adam", learning_rate=.001,
               objective="MSE on artificial holdouts only, as official ModernTCN imputation",
               checkpoint_selection="2018 fixed random-20% MAE; same as SAITS",
               train_windows=len(train), train_mask="random 20% of observed core values, fresh per batch",
               normalization=dict(mean=mean, std=std),
               parameters_total=sum(p.numel() for p in model.net.parameters())))
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model.fit({"X": ((train-mean)/std).astype(np.float32)}, {"X": x, "X_ori": truth})
    active = sum(p.numel() for p in model.net.parameters() if p.grad is not None)
    evaluate(model, data, 2018, window, directory, "validation", seed, args.reference)
    write_json(directory/"completed.json", dict(best_epoch=model.best_epoch, epochs=len(model.history),
               training_seconds=time.monotonic()-start, parameters_gradient_active=active,
               gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2))
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature-high", type=float, default=75)
    parser.add_argument("--temperature-resume", type=float, default=65)
    parser.add_argument("--batch-delay", type=float, default=.01)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 2:
        parser.error("epochs/patience must be positive; batch size >=2 for batch normalization")
    output, args.reference = args.output_dir.resolve(), args.reference.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.stdout, output/"suite.log")
    cache = args.reference/"prepared_data.npz"
    config = dict(reference=str(args.reference), cache_sha256=data_digest(cache), windows=[31,61], seeds=SEEDS,
                  epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, learning_rate=.001,
                  split=dict(train=list(TRAIN_YEARS), validation=2018, test=2019),
                  temperature_high=args.temperature_high, temperature_resume=args.temperature_resume,
                  batch_delay=args.batch_delay, memory_fraction=.65,
                  torch=torch.__version__, upstream_commit="56a9a2c018385cd5acef015378cae7f084d1b11c",
                  note="Exploratory reuse of previously viewed 2019; no spatial/ERA5/FY3D inputs")
    if (output/"suite_config.json").exists():
        if json.loads((output/"suite_config.json").read_text(encoding="utf-8")) != json.loads(json.dumps(config)):
            raise ValueError("Resume refused: configuration/cache differs")
    else:
        write_json(output/"suite_config.json", config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; training not started")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.65, 0)
    torch.backends.cudnn.benchmark = False
    guard = GPUGuard(output, args.temperature_high, args.temperature_resume, args.batch_delay)
    begin = time.monotonic()
    try:
        guard(force=True)
        with np.load(cache) as f:
            data = {k:f[k] for k in f.files}
        write_json(output/"data_audit.json", validate_data(data))
        details = output/"details"
        details.mkdir(exist_ok=True)
        for window in (31, 61):
            for seed in SEEDS:
                directory = details/f"moderntcn_{window}d_random_seed{seed}"
                directory.mkdir(exist_ok=True)
                guard.current_run = directory.name
                write_json(output/"suite_status.json", dict(stage="training", run=directory.name, pid=os.getpid()))
                if not (directory/"completed.json").exists():
                    if (directory/"epoch_metrics.csv").exists():
                        raise FileExistsError(f"Incomplete run; preserve it and use a new output: {directory}")
                    log(f"START {directory.name}")
                    run_training(args, data, guard, directory, window, seed)
                    log(f"FINISHED {directory.name}")
        # Freeze model choice before any current-suite 2019 prediction.
        import csv
        scores = []
        for window in (31,61):
            values=[]
            for seed in SEEDS:
                f=details/f"moderntcn_{window}d_random_seed{seed}/validation_metrics.csv"
                with f.open(encoding="utf-8-sig") as h:rows=list(csv.DictReader(h))
                values.append(float(np.mean([float(r["mae"]) for r in rows if r["group"]=="all" and r["method"]=="ModernTCN"])))
            scores.append(dict(window=window, validation_macro_mae=float(np.mean(values))))
        decision=dict(ranking=sorted(scores,key=lambda r:r['validation_macro_mae']),
                      selected_window=min(scores,key=lambda r:r['validation_macro_mae'])['window'],
                      rule="equal-weight mean of five 2018 scenario MAEs, averaged across three seeds",
                      frozen_before_current_test=True, test_previously_seen=True)
        selection=output/"selection_frozen_before_test.json"
        if selection.exists():
            if json.loads(selection.read_text(encoding="utf-8"))!=decision:raise ValueError("Selection changed on resume")
        else:write_json(selection,decision)
        for window in (31,61):
            for seed in SEEDS:
                directory=details/f"moderntcn_{window}d_random_seed{seed}"
                if (directory/"test_metrics.csv").exists():continue
                guard.current_run=directory.name+"_test"
                write_json(output/"suite_status.json",dict(stage="testing",run=guard.current_run,pid=os.getpid()))
                guard(force=True)
                checkpoint=torch.load(directory/"checkpoints/best_model.pt",map_location="cpu",weights_only=False)
                model=ModernTCNPilot(n_steps=window,saving_path=directory/"checkpoints",seed=seed,
                                     batch_size=args.batch_size,batch_guard=guard)
                model.net.load_state_dict(checkpoint["state_dict"])
                model.best_epoch=checkpoint["epoch"]
                evaluate(model,data,2019,window,directory,"test",seed,args.reference)
                model._status("completed",split=2019,selected_epoch=model.best_epoch)
                del model
                gc.collect();torch.cuda.empty_cache()
        from report_fy3c_moderntcn_baseline import generate_report
        generate_report(output,args.reference)
        guard(force=True)
        write_json(output/"suite_status.json",dict(stage="completed",pid=os.getpid(),
                   elapsed_seconds=time.monotonic()-begin,peak_temperature_c=guard.peak_temp,
                   peak_gpu_memory_mib=guard.peak_memory,thermal_pauses=guard.pause_count))
        log(f"ALL DONE: selected {decision['selected_window']}d; peak {guard.peak_temp} C")
    except BaseException as exc:
        write_json(output/"suite_status.json",dict(stage="stopped" if (output/"STOP").exists() else "failed",
                   pid=os.getpid(),error=str(exc),traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
