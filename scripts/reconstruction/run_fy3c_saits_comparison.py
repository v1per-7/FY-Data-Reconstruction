"""Reproducible, serial SAITS repeats and 2x2 ablation with thermal protection.

Reference cohort, training anchors and evaluation masks are fixed independently
of model seeds. The 61-day input extends the SAME 31-day core by 15 days per
side, without crossing year splits. Only core dates are scored.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime

import numpy as np

from run_fy3c_saits_pilot import (
    PROJECT_ROOT, DEFAULT_DATA_ROOT, TRAIN_YEARS, VALIDATION_YEAR, TEST_YEAR,
    discover_files, read_sampled_series, select_pixels, year_window_candidates,
    draw_windows, make_random_mask, linear_interpolation, metric_record,
    write_csv, save_learning_curve, save_natural_gap_demo, log,
)

SCENARIOS = ("random_20pct", "gap_1d", "gap_3d", "gap_7d", "gap_14d")
SEEDS = (20261026, 20261027, 20261028)
SCHEMES = (("A", 31, "random"), ("B", 31, "mixed"),
           ("C", 61, "random"), ("D", 61, "mixed"))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


class Tee:
    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8", buffering=1)

    def write(self, value):
        self.stream.write(value)
        self.file.write(value)

    def flush(self):
        self.stream.flush()
        self.file.flush()


class GPUGuard:
    """Check at batch boundaries, throttle lightly and pause on high temperature.

    Telemetry failure aborts GPU work instead of silently disabling protection.
    STOP file requests a graceful failure at the next batch boundary.
    """
    def __init__(self, output, high=75, resume=65, batch_delay=0.005,
                 query=None, clock=None, sleep=None):
        if not 35 <= resume < high <= 80:
            raise ValueError("Expected 35 <= resume < high <= 80 degC")
        self.output = Path(output)
        self.high, self.resume, self.batch_delay = high, resume, batch_delay
        self.clock, self.sleep = clock or time.monotonic, sleep or time.sleep
        self.query = query or self._query
        self.last = -1e20
        self.peak_temp, self.peak_memory = 0.0, 0.0
        self.pause_seconds, self.pause_count = 0.0, 0
        self.current_run = "initialization"
        self.telemetry = []

    @staticmethod
    def _query():
        command = ["nvidia-smi", "--id=0", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw",
                   "--format=csv,noheader,nounits"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        fields = result.stdout.strip().splitlines()[0].split(",")
        return [float(value.strip()) if value.strip() not in ("[N/A]", "N/A") else None
                for value in fields]

    def _sample(self, state):
        values = self.query()
        if values[0] is None or not 0 < values[0] < 110:
            raise RuntimeError("GPU temperature unavailable; refusing unmonitored training")
        self.last = self.clock()
        self.peak_temp = max(self.peak_temp, values[0])
        self.peak_memory = max(self.peak_memory, values[2] or 0)
        record = dict(time=datetime.now().isoformat(timespec="seconds"), run=self.current_run,
                      temperature_c=values[0], utilization_pct=values[1],
                      memory_used_mib=values[2], power_w=values[3], state=state)
        self.telemetry.append(record)
        # Append each sample for live inspection and recovery after interruption.
        import csv
        path = self.output / "gpu_telemetry.csv"
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8-sig" if not exists else "utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(record))
            if not exists:
                writer.writeheader()
            writer.writerow(record)
        write_json(self.output / "gpu_status.json", record)
        return values[0]

    def __call__(self, force=False):
        if (self.output / "STOP").exists():
            raise RuntimeError("STOP file detected: user requested termination")
        if self.batch_delay:
            self.sleep(self.batch_delay)
        if force or self.clock()-self.last >= 3:
            temperature = self._sample("running")
            if temperature >= self.high:
                import torch
                torch.cuda.synchronize()
                began = self.clock()
                self.pause_count += 1
                log(f"THERMAL PAUSE: {temperature} C >= {self.high} C; resume <= {self.resume} C")
                while temperature > self.resume:
                    if (self.output / "STOP").exists():
                        raise RuntimeError("STOP requested during thermal pause")
                    self.sleep(5)
                    temperature = self._sample("cooling")
                    if self.clock()-began > 1200:
                        raise RuntimeError("GPU did not cool within 20 minutes; training stopped")
                self.pause_seconds += self.clock()-began
                log(f"GPU cooled to {temperature} C; resuming")


def extend_windows(series, dates, starts, pixels, window):
    """Same 31-day target dates; padded context never borrows another year."""
    offsets = np.arange(window)-(window-31)//2
    positions = starts[:, None] + offsets
    clipped = positions.clip(0, len(dates)-1)
    result = series[clipped, pixels[:, None]].copy()
    years = np.asarray([d.year for d in dates])
    eligible = ((positions >= 0) & (positions < len(dates))
                & (years[clipped] == years[starts, None]))
    result[~eligible] = np.nan
    return result[..., None].astype(np.float32)


def hidden_masks(core, random_mask):
    masks = {SCENARIOS[0]: random_mask.copy()}
    for length in (1, 3, 7, 14):
        mask = np.zeros(core.shape, bool)
        start = (31-length)//2
        mask[:, start:start+length] = np.isfinite(core[:, start:start+length])
        remaining = np.isfinite(np.where(mask, np.nan, core)).sum(axis=(1, 2))
        mask[remaining == 0] = False
        masks[f"gap_{length}d"] = mask
    return masks


def prepare(args, output):
    cache = output / "prepared_data.npz"
    if cache.exists():
        log("Reusing fixed prepared_data.npz")
        with np.load(cache) as data:
            return {key: data[key] for key in data.files}
    original = args.reference
    reference_config = json.loads((original/"run_config.json").read_text(encoding="utf-8"))
    # Reproduce ALL original sampling RNG calls exactly. Model seeds are separate.
    rng = np.random.default_rng(reference_config["seed"])
    files = discover_files(args.data_root)
    dates, candidates, candidate_coords, counts = read_sampled_series(files, args.data_root, rng)
    settings = argparse.Namespace(min_train_days=100, max_pixels=4096)
    series, coords, summary = select_pixels(dates, candidates, candidate_coords, settings, rng)
    del candidates
    with np.load(original/"selected_pixels.npz") as previous:
        np.testing.assert_array_equal(coords[:, 0], previous["rows"])
        np.testing.assert_array_equal(coords[:, 1], previous["cols"])
    data = {"series": series, "coords": coords,
            "dates": np.asarray([d.isoformat() for d in dates])}
    for year in range(2014, 2020):
        starts, pixels = year_window_candidates(dates, series, year, 31,
                                               7 if year in TRAIN_YEARS else 31, 5)
        core, meta, _ = draw_windows(series, coords, starts, pixels, 2000, 31, rng)
        data[f"core_{year}"] = core
        for key in ("starts", "pixels"):
            data[f"{key}_{year}"] = meta[key]
        data[f"extended_{year}"] = extend_windows(series, dates, meta["starts"], meta["pixels"], 61)
        np.testing.assert_equal(data[f"extended_{year}"][:, 15:46], core)
    train = np.concatenate([data[f"core_{year}"] for year in TRAIN_YEARS])
    mean, std = float(np.nanmean(train)), float(np.nanstd(train))
    assert abs(mean-reference_config["training_normalization"]["mean"]) < 1e-7
    data["mean"], data["std"] = np.array(mean), np.array(std)
    # Reproduce original masks on normalized values, then apply them to raw values.
    _, val_mask = make_random_mask((data["core_2018"]-mean)/std, 0.2, rng)
    _, test_mask = make_random_mask((data["core_2019"]-mean)/std, 0.2, rng)
    data["random_mask_2018"], data["random_mask_2019"] = val_mask, test_mask
    with np.load(original/"test_predictions.npz") as previous:
        np.testing.assert_equal(data["core_2019"], previous["test_truth"])
        np.testing.assert_array_equal(test_mask, previous["random_mask"])
    train_counts = np.isfinite(series[:1461]).sum(axis=0) # 2014--2017 includes leap 2016
    rates = train_counts / 1461
    quantiles = np.quantile(rates, [1/3, 2/3])
    data["observation_group"] = np.searchsorted(quantiles, rates, side="right")
    np.savez_compressed(cache, **data)
    write_json(output/"data_manifest.json", dict(
        original_cohort_verified=True, original_test_truth_and_mask_verified=True,
        selected_pixel_summary=summary, files_by_year=counts,
        observation_rate_tertile_edges=quantiles.tolist(),
        normalization=dict(mean=mean, std=std),
        note="2014-2017 observation rates use all calendar days (1461), including missing files"))
    log(f"Prepared exact original cohort and masks; train mean={mean:.6f}, std={std:.6f}")
    return data


def evaluate(model, data, year, window, directory, prefix, scheme, seed):
    core = data[f"core_{year}"]
    full = data[f"core_{year}" if window == 31 else f"extended_{year}"]
    mean, std = float(data["mean"]), float(data["std"])
    masks = hidden_masks(core, data[f"random_mask_{year}"])
    rows, arrays = [], {}
    offset = (window-31)//2
    pixels, starts = data[f"pixels_{year}"], data[f"starts_{year}"]
    for scenario, mask in masks.items():
        x = full.copy()
        core_input = x[:, offset:offset+31]
        core_input[mask] = np.nan
        keep = mask.any(axis=(1, 2))
        if not keep.any():
            raise RuntimeError(f"No evaluable observations: {year} {scenario}")
        predicted = np.full(core.shape, np.nan, np.float32)
        linear = np.full(core.shape, np.nan, np.float32)
        predicted[keep] = model.impute({"X": ((x[keep]-mean)/std).astype(np.float32)})[:, offset:offset+31]*std+mean
        linear[keep] = linear_interpolation(x[keep])[:, offset:offset+31]
        # All methods, clipping variants and groups score exactly the same points.
        for method, values in (("SAITS", predicted), ("SAITS_clipped", np.clip(predicted, 0, 1)),
                               ("linear_interpolation", linear)):
            rows.append(dict(split=year, scheme=scheme, seed=seed, group="all",
                             **metric_record(scenario, method, values, core, mask)))
            for group_id, name in enumerate(("low", "medium", "high")):
                group_mask = mask & (data["observation_group"][pixels] == group_id)[:, None, None]
                record = metric_record(scenario, method, values, core, group_mask)
                rows.append(dict(split=year, scheme=scheme, seed=seed, group=name, **record))
        # Point format is compact and includes IDs for clustered bootstrap.
        sample_i, day_i, _ = np.where(mask)
        arrays[f"{scenario}_truth"] = core[mask]
        arrays[f"{scenario}_saits"] = predicted[mask]
        arrays[f"{scenario}_linear"] = linear[mask]
        arrays[f"{scenario}_pixel"] = pixels[sample_i]
        arrays[f"{scenario}_date_index"] = starts[sample_i]+day_i
        arrays[f"{scenario}_group"] = data["observation_group"][pixels[sample_i]]
        if scenario == "gap_7d":
            arrays["example_truth"] = core[:100]
            arrays["example_input"] = x[:100]
            arrays["example_prediction"] = predicted[:100]
            arrays["example_linear"] = linear[:100]
            arrays["example_mask"] = mask[:100]
            arrays["example_pixel"] = pixels[:100]
            arrays["example_start"] = starts[:100]
    write_csv(directory/f"{prefix}_metrics.csv", rows)
    np.savez_compressed(directory/f"{prefix}_predictions.npz", **arrays)
    return rows


def train_one(args, output, data, guard, scheme, window, mode, seed):
    import torch
    from fy3c_saits_training import SAITSPilot
    directory = output/f"{scheme}_{window}d_{mode}_seed{seed}"
    directory.mkdir(exist_ok=True)
    guard.current_run = directory.name
    if (directory/"completed.json").exists():
        log(f"Skipping completed {directory.name}")
        return
    if (directory/"epoch_metrics.csv").exists():
        raise FileExistsError(f"Incomplete training exists: {directory}; use a new output directory")
    guard(force=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    mean, std = float(data["mean"]), float(data["std"])
    prefix = "core" if window == 31 else "extended"
    train = np.concatenate([data[f"{prefix}_{year}"] for year in TRAIN_YEARS])
    val_truth = ((data[f"{prefix}_2018"]-mean)/std).astype(np.float32)
    val_x = val_truth.copy()
    val_x[:, (window-31)//2:(window-31)//2+31][data["random_mask_2018"]] = np.nan
    model = SAITSPilot(
        n_steps=window, n_features=1, n_layers=2, d_model=32, n_heads=2,
        d_k=16, d_v=16, d_ffn=64, dropout=0.1, batch_size=64,
        epochs=20, patience=5, device="cuda:0", saving_path=directory/"checkpoints",
        mask_rate=0.2, seed=seed, training_mask_mode=mode,
        core_steps=31, block_lengths=(3, 7, 14), batch_guard=guard)
    model.normalization_mean, model.normalization_std = mean, std
    write_json(directory/"run_config.json", dict(
        scheme=scheme, window=window, training_mask_mode=mode, seed=seed,
        batch_size=64, epochs=20, patience=5, learning_rate=0.001,
        early_stop="2018 fixed random-20% core MAE; identical to pilot criterion",
        selection="2018 unweighted mean MAE of five scenarios, averaged over 3 seeds",
        normalization=dict(mean=mean, std=std),
        mixed_mask="50% random / 50% block (3,7,14 days); block within core31; fallback if no target",
        parameters=sum(p.numel() for p in model.net.parameters())))
    log(f"START {directory.name}; parameters={sum(p.numel() for p in model.net.parameters()):,}")
    started = time.monotonic()
    model.fit({"X": ((train-mean)/std).astype(np.float32)}, {"X": val_x, "X_ori": val_truth})
    training_seconds = time.monotonic()-started
    save_learning_curve(model, directory)
    evaluate(model, data, VALIDATION_YEAR, window, directory, "validation", scheme, seed)
    result = dict(scheme=scheme, window=window, mode=mode, seed=seed,
                  best_epoch=model.best_epoch, epochs=len(model.history),
                  training_seconds=training_seconds,
                  gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                  gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                  masking_counts=model.masking_counts)
    model._status("trained_and_validated", selected_epoch=model.best_epoch,
                  completed_epochs=len(model.history), training_seconds=training_seconds)
    write_json(directory/"completed.json", result)
    log(f"FINISH {directory.name}: {training_seconds:.1f}s, best_epoch={model.best_epoch}")
    del model, train, val_truth, val_x
    gc.collect()
    torch.cuda.empty_cache()


def choose_on_validation(output):
    import csv
    scores = []
    for scheme, window, mode in SCHEMES:
        for seed in SEEDS:
            directory = output/f"{scheme}_{window}d_{mode}_seed{seed}"
            with (directory/"validation_metrics.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            selected = [r for r in rows if r["group"] == "all" and r["method"] == "SAITS"]
            assert len(selected) == 5
            scores.append(dict(scheme=scheme, seed=seed,
                               validation_macro_mae=float(np.mean([float(r["mae"]) for r in selected]))))
    write_csv(output/"validation_selection.csv", scores)
    ranking = sorted((dict(scheme=s[0], mean_validation_mae=float(np.mean(
        [r["validation_macro_mae"] for r in scores if r["scheme"] == s[0]]))) for s in SCHEMES),
        key=lambda r: r["mean_validation_mae"])
    decision = dict(selected_scheme=ranking[0]["scheme"], ranking=ranking,
                    frozen_before_test=True, time=datetime.now().isoformat(),
                    criterion="Equal-weight mean of 5 scenario MAEs on 2018; mean across 3 training seeds")
    write_json(output/"selection_frozen_before_test.json", decision)
    log(f"Validation selection FROZEN BEFORE testing: {decision}")
    return decision


def test_one(output, data, guard, scheme, window, mode, seed):
    import torch
    from fy3c_saits_training import SAITSPilot
    directory = output/f"{scheme}_{window}d_{mode}_seed{seed}"
    if (directory/"test_metrics.csv").exists():
        return
    guard.current_run = directory.name+"_test"
    guard(force=True)
    checkpoint = torch.load(directory/"checkpoints"/"best_model.pt", map_location="cpu", weights_only=False)
    model = SAITSPilot(
        n_steps=window, n_features=1, n_layers=2, d_model=32, n_heads=2,
        d_k=16, d_v=16, d_ffn=64, dropout=0.1, batch_size=64,
        epochs=20, patience=5, device="cuda:0", saving_path=directory/"checkpoints", batch_guard=guard)
    model.net.load_state_dict(checkpoint["state_dict"])
    model.best_epoch = checkpoint["epoch"]
    evaluate(model, data, TEST_YEAR, window, directory, "test", scheme, seed)
    model._status("completed", split=2019, scheme=scheme, seed=seed)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reference", type=Path, default=PROJECT_ROOT/"archive/01_早期模型实验/fy3c_saits_pilot/run_20261026_v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--temperature-high", type=float, default=75)
    parser.add_argument("--temperature-resume", type=float, default=65)
    parser.add_argument("--batch-delay", type=float, default=0.005)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.stdout, output/"suite.log")
    import torch
    import matplotlib
    matplotlib.use("Agg")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; GPU experiment not started")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.65, 0)
    torch.backends.cudnn.benchmark = False
    guard = GPUGuard(output, args.temperature_high, args.temperature_resume, args.batch_delay)
    begin = time.monotonic()
    config = dict(seeds=SEEDS, schemes=SCHEMES, reference=str(args.reference),
                  split=dict(train=TRAIN_YEARS, validation=2018, test=2019),
                  scenarios=SCENARIOS, thermal_pause_c=guard.high, thermal_resume_c=guard.resume,
                  memory_fraction=0.65, batch_delay_seconds=guard.batch_delay,
                  device=torch.cuda.get_device_name(), torch=torch.__version__,
                  cohort_seed=20261026, test_is_exploratory_reuse_of_2019=True,
                  core="Same original 31-day target windows for all schemes; 61 adds 15 days per side",
                  validation_selection="Mean 5-scenario raw MAE over 3 seeds; frozen before test",
                  seeds_meaning="Initialization, shuffle, dropout and training masks; evaluation samples/masks fixed")
    config_path = output/"suite_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != json.loads(json.dumps(config)):
            raise ValueError("Cannot resume with changed experiment configuration")
    else:
        write_json(config_path, config)
    try:
        guard(force=True)
        write_json(output/"suite_status.json", dict(stage="preparing", pid=os.getpid()))
        data = prepare(args, output)
        for scheme, window, mode in SCHEMES:
            for seed in SEEDS:
                write_json(output/"suite_status.json", dict(stage="training", scheme=scheme,
                    seed=seed, pid=os.getpid(), elapsed_seconds=time.monotonic()-begin))
                train_one(args, output, data, guard, scheme, window, mode, seed)
        decision = choose_on_validation(output)
        write_json(output/"suite_status.json", dict(stage="testing", selected=decision["selected_scheme"], pid=os.getpid()))
        for scheme, window, mode in SCHEMES:
            for seed in SEEDS:
                test_one(output, data, guard, scheme, window, mode, seed)
        # CPU analysis runs after all GPU work, with no extra training or tuning.
        from report_fy3c_saits_comparison import generate_report
        write_json(output/"suite_status.json", dict(stage="reporting", pid=os.getpid()))
        generate_report(output, args.reference)
        guard(force=True)
        summary = dict(stage="completed", pid=os.getpid(), elapsed_seconds=time.monotonic()-begin,
                       peak_temperature_c=guard.peak_temp, peak_gpu_memory_mib=guard.peak_memory,
                       thermal_pauses=guard.pause_count, thermal_pause_seconds=guard.pause_seconds)
        write_json(output/"suite_status.json", summary)
        log(f"ALL DONE {summary}")
    except BaseException as exc:
        write_json(output/"suite_status.json", dict(stage="failed", error=str(exc), pid=os.getpid(),
                   traceback=traceback.format_exc(), elapsed_seconds=time.monotonic()-begin))
        raise


if __name__ == "__main__":
    main()
