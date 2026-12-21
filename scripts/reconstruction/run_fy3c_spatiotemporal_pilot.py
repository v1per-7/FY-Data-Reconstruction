"""FY-3C neighborhood-support audit and paired spatial-imputation pilot."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from fy3c_moderntcn_training import architecture
from run_fy3c_saits_comparison import SEEDS, hidden_masks, write_json
from run_fy3c_saits_pilot import (
    DEFAULT_DATA_ROOT, PROJECT_ROOT, TRAIN_YEARS, linear_interpolation,
    metric_record, write_csv,
)
from official_moderntcn.model import ModernTCN


DEFAULT_REFERENCE = PROJECT_ROOT / "archive/01_早期模型实验/fy3c_saits_comparison/run_20261102_v1"
DATE_RE = re.compile(r"_(\d{8})_")
CENTER_3 = 4
CENTER_5 = 12
PATCH_3 = np.asarray([6, 7, 8, 11, 12, 13, 16, 17, 18])
SEASONS = ("DJF", "MAM", "JJA", "SON")


def discover_files(root):
    result = {}
    for path in sorted(Path(root).rglob("*.HDF")):
        match = DATE_RE.search(path.name)
        if match:
            stamp = match.group(1)
            current = date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))
            if 2014 <= current.year <= 2019:
                if current in result:
                    raise ValueError(f"Duplicate file for {current}: {path}")
                result[current] = path
    if not result:
        raise FileNotFoundError(f"No FY-3C HDF files found under {root}")
    return result


def valid_physical_values(dataset, raw):
    fill = np.asarray(dataset.attrs["FillValue"]).reshape(-1)[0]
    valid_range = np.asarray(dataset.attrs["valid_range"]).reshape(-1)
    slope = float(np.asarray(dataset.attrs["Slope"]).reshape(-1)[0])
    intercept = float(np.asarray(dataset.attrs["Intercept"]).reshape(-1)[0])
    valid = (raw != fill) & (raw >= valid_range[0]) & (raw <= valid_range[1])
    values = raw.astype(np.float32) * slope + intercept
    values[~valid] = np.nan
    return values


def orbit_composite(hdf):
    a_ds, d_ds = hdf["VSM_A"], hdf["VSM_D"]
    a, d = valid_physical_values(a_ds, a_ds[:]), valid_physical_values(d_ds, d_ds[:])
    av, dv = np.isfinite(a), np.isfinite(d)
    result = np.full(a.shape, np.nan, np.float32)
    result[av & ~dv] = a[av & ~dv]
    result[dv & ~av] = d[dv & ~av]
    both = av & dv
    result[both] = (a[both] + d[both]) * 0.5
    return result


def extract_patches(grid, rows, cols, radius=1):
    offsets = [(dr, dc) for dr in range(-radius, radius + 1)
               for dc in range(-radius, radius + 1)]
    result = np.full((len(rows), len(offsets)), np.nan, np.float32)
    height, width = grid.shape
    for index, (dr, dc) in enumerate(offsets):
        rr, cc = rows + dr, cols + dc
        inside = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
        result[inside, index] = grid[rr[inside], cc[inside]]
    return result


def build_patch_windows(data, files, output):
    """Read each HDF once and materialize only the fixed 31-day sample windows."""
    coords = data["coords"].astype(np.int64)
    rows, cols = coords[:, 0], coords[:, 1]
    dates = [date.fromisoformat(str(item)) for item in data["dates"]]
    day_index = {value: index for index, value in enumerate(dates)}
    result = {}
    for year in range(2014, 2020):
        year_dates = [value for value in dates if value.year == year]
        daily = np.full((len(year_dates), len(coords), 25), np.nan, np.float32)
        local_day = {value: i for i, value in enumerate(year_dates)}
        for current, path in files.items():
            if current.year != year:
                continue
            with h5py.File(path, "r") as hdf:
                if hdf["VSM_A"].shape != (586, 1383) or hdf["VSM_D"].shape != (586, 1383):
                    raise ValueError(f"Unexpected FY grid in {path}")
                composite = orbit_composite(hdf)
            daily[local_day[current]] = extract_patches(composite, rows, cols, 2)
        starts = data[f"starts_{year}"].astype(np.int64) - day_index[year_dates[0]]
        pixels = data[f"pixels_{year}"].astype(np.int64)
        offsets = np.arange(31)
        positions = starts[:, None] + offsets
        if positions.min() < 0 or positions.max() >= len(year_dates):
            raise ValueError(f"A sample window crosses calendar year {year}")
        patches = daily[positions, pixels[:, None], :]
        centers = data[f"core_{year}"][..., 0]
        np.testing.assert_allclose(patches[:, :, CENTER_5], centers, rtol=0, atol=1e-6,
                                   equal_nan=True)
        result[f"patch_{year}"] = patches
        print(f"Prepared {year}: files={sum(d.year == year for d in files)} "
              f"windows={len(patches)} patches={patches.shape}", flush=True)
    np.savez_compressed(output, **result)
    return result


def contiguous_gap_lengths(series):
    lengths = []
    for row in series:
        missing = ~np.isfinite(row)
        edges = np.diff(np.r_[False, missing, False].astype(np.int8))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        lengths.extend((ends - starts).tolist())
    return np.asarray(lengths, dtype=np.int16)


def support_diagnostics(patches, center_series, pixels, starts, observation_groups):
    center_missing = ~np.isfinite(center_series)
    sample_index, day_index = np.where(center_missing)
    pixel_day = np.column_stack((pixels[sample_index], starts[sample_index] + day_index))
    _, unique_rows = np.unique(pixel_day, axis=0, return_index=True)
    sample_index, day_index = sample_index[unique_rows], day_index[unique_rows]
    unique_missing = np.zeros_like(center_missing)
    unique_missing[sample_index, day_index] = True
    rows = []
    for side in (3, 5):
        if side == 3:
            channels = PATCH_3.tolist()
            center_channel = CENTER_5
        else:
            channels = list(range(25))
            center_channel = CENTER_5
        neighbor_channels = [i for i in channels if i != center_channel]
        values = patches[:, :, neighbor_channels]
        counts = np.isfinite(values).sum(axis=2)
        total_targets = int(unique_missing.sum())
        target_counts = counts[unique_missing]
        for threshold in (1, 2, 4, 6):
            if threshold > len(neighbor_channels):
                continue
            rows.append(dict(neighborhood=f"{side}x{side}", neighbor_pixels=len(neighbor_channels),
                             support_threshold=threshold, natural_missing_targets=total_targets,
                             targets_with_support=int((target_counts >= threshold).sum()),
                             support_fraction=float((target_counts >= threshold).mean()) if total_targets else None,
                             mean_available_neighbors=float(target_counts.mean()) if total_targets else None,
                             median_available_neighbors=float(np.median(target_counts)) if total_targets else None,
                             observation_group=None))
        for group_id, name in enumerate(("low", "medium", "high")):
            group_mask = unique_missing & (observation_groups[pixels] == group_id)[:, None]
            group_counts = counts[group_mask]
            rows.append(dict(neighborhood=f"{side}x{side}", neighbor_pixels=len(neighbor_channels),
                             support_threshold=1, natural_missing_targets=int(group_mask.sum()),
                             targets_with_support=int((group_counts >= 1).sum()),
                             support_fraction=float((group_counts >= 1).mean()) if group_counts.size else None,
                             mean_available_neighbors=float(group_counts.mean()) if group_counts.size else None,
                             median_available_neighbors=float(np.median(group_counts)) if group_counts.size else None,
                             observation_group=name))
    return rows, unique_missing


class CenterModernTCN(nn.Module):
    def __init__(self, n_channels, window):
        super().__init__()
        config = architecture(window)
        config.update(nvars=n_channels, c_in=n_channels)
        self.backbone = ModernTCN(**config)
        self.n_channels = n_channels
        self.center_channel = CENTER_3 if n_channels == 9 else 0

    def forward(self, values, visible):
        # ModernTCN expects [batch, channels, time] and uses the mask in RevIN.
        x = (torch.nan_to_num(values) * visible).transpose(1, 2)
        mask = visible.to(values.dtype)
        counts = mask.sum(dim=1, keepdim=True)
        if torch.all(counts > 0):
            return self.backbone(x, mask=mask)

        # The upstream RevIN divides by each channel's visible count. A fully
        # missing neighbor has no mean/variance, so use neutral (0, 1) stats.
        x_encoded = x.transpose(1, 2)
        count = counts.clamp_min(1)
        mean = (x_encoded * mask).sum(dim=1, keepdim=True) / count
        centered = (x_encoded - mean).masked_fill(mask == 0, 0)
        std = torch.sqrt((centered.square().sum(dim=1, keepdim=True) / count).clamp_min(0) + 1e-5)
        std = torch.where(counts > 0, std, torch.ones_like(std))
        normalized = centered / std
        features = self.backbone.forward_feature(normalized.transpose(1, 2), te=None)
        prediction = self.backbone.head_imputation2(features).transpose(1, 2)
        return prediction * std + mean


def make_hidden_training(values, rng, rate=0.2):
    x = values.copy()
    center_channel = CENTER_3 if x.shape[2] == 9 else 0
    center = x[:, :, center_channel]
    visible_center = np.isfinite(center)
    hidden = np.zeros(center.shape, dtype=bool)
    for i in range(len(x)):
        valid = np.flatnonzero(visible_center[i])
        if valid.size >= 2:
            count = min(valid.size - 1, max(1, round(valid.size * rate)))
            selected = rng.choice(valid, count, replace=False)
            hidden[i, selected] = True
            x[i, selected, center_channel] = np.nan
    return x, hidden


class InMemoryThermalGuard:
    """Pause at batch boundaries if the GPU is hot; never writes telemetry."""
    def __init__(self, high=75, resume=65):
        self.high, self.resume = high, resume
        self.last_check = 0.0

    @staticmethod
    def temperature():
        result = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        return float(result.stdout.strip().splitlines()[0])

    def __call__(self):
        if time.monotonic() - self.last_check < 5:
            return
        temperature = self.temperature()
        self.last_check = time.monotonic()
        if temperature >= self.high:
            print(f"Thermal pause at {temperature:.0f} C; waiting until <= {self.resume} C", flush=True)
            while temperature > self.resume:
                time.sleep(10)
                temperature = self.temperature()
            self.last_check = time.monotonic()


def as_tensor(values, mean, std, device):
    normalized = (values - mean) / std
    visible = np.isfinite(normalized)
    return (torch.from_numpy(np.nan_to_num(normalized).astype(np.float32)).to(device),
            torch.from_numpy(visible).to(device))


def fit_model(train, validation, val_hide, mean, std, output, seed, *, max_epochs,
              patience, batch_size, device, channels, thermal_guard, suite_output=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CenterModernTCN(channels, 31).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = np.random.default_rng(seed + 3000)
    history = []
    best_mae, best_epoch, stale = float("inf"), 0, 0
    best_state = None
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        total_loss, n_batches = 0., 0
        for start in range(0, len(order), batch_size):
            thermal_guard()
            ids = order[start:start+batch_size]
            truth = train[ids]
            x, hidden = make_hidden_training(truth, rng)
            x_t, visible_t = as_tensor(x, mean, std, device)
            center_channel = model.center_channel
            target = (truth[:, :, center_channel] - mean) / std
            target_t = torch.from_numpy(np.nan_to_num(target).astype(np.float32)).to(device)
            hidden_t = torch.from_numpy(hidden).to(device)
            prediction = model(x_t, visible_t)[:, :, center_channel]
            if not hidden_t.any():
                continue
            loss = (prediction[hidden_t] - target_t[hidden_t]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss: {output.name}, epoch={epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            n_batches += 1

        model.eval()
        val_truth = validation[:, :, model.center_channel]
        x_val = validation.copy()
        x_val[:, :, model.center_channel][val_hide] = np.nan
        x_t, visible_t = as_tensor(x_val, mean, std, device)
        target = (val_truth - mean) / std
        target_t = torch.from_numpy(np.nan_to_num(target).astype(np.float32)).to(device)
        mask_t = torch.from_numpy(val_hide).to(device)
        abs_sum, sq_sum, count = 0., 0., 0
        with torch.no_grad():
            for start in range(0, len(validation), batch_size):
                thermal_guard()
                end = start + batch_size
                pred = model(x_t[start:end], visible_t[start:end])[:, :, model.center_channel]
                err = pred[mask_t[start:end]] - target_t[start:end][mask_t[start:end]]
                abs_sum += float(err.abs().sum())
                sq_sum += float(err.square().sum())
                count += err.numel()
        mae = abs_sum / count * std
        rmse = math.sqrt(sq_sum / count) * std
        improved = mae < best_mae
        if improved:
            best_mae, best_epoch, stale = mae, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(dict(state_dict=best_state, epoch=epoch, seed=seed,
                            channels=channels, window=31), output / "best_model.pt")
        else:
            stale += 1
        row = dict(epoch=epoch, train_loss=total_loss / max(1, n_batches),
                   validation_mae=mae, validation_rmse=rmse, improved=int(improved),
                   batches=n_batches)
        history.append(row)
        write_csv(output / "epoch_metrics.csv", history)
        if suite_output is not None:
            write_json(Path(suite_output) / "run_status.json", dict(stage="training", run=output.name,
                       epoch=epoch, best_epoch=best_epoch, best_validation_mae=best_mae))
        print(f"{output.name} epoch={epoch:03d}/{max_epochs} train_mse={row['train_loss']:.5f} "
              f"val_MAE={mae:.5f} val_RMSE={rmse:.5f} best={best_epoch} "
              f"stale={stale}/{patience}", flush=True)
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError("No validation checkpoint created")
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def load_completed_training(folder, channels, device, patience, max_epochs):
    history_path, checkpoint_path = folder / "epoch_metrics.csv", folder / "best_model.pt"
    if not history_path.exists() or not checkpoint_path.exists():
        return None
    with history_path.open(encoding="utf-8-sig", newline="") as handle:
        history = list(csv.DictReader(handle))
    for row in history:
        for key in ("epoch", "train_loss", "validation_mae", "validation_rmse", "improved", "batches"):
            row[key] = float(row[key]) if key in ("train_loss", "validation_mae", "validation_rmse") else int(row[key])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    last_epoch = int(history[-1]["epoch"]) if history else 0
    if last_epoch < max_epochs and last_epoch - int(checkpoint["epoch"]) < patience:
        return None
    model = CenterModernTCN(channels, 31).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, history, int(checkpoint["epoch"])


def infer(model, patches, hide, mean, std, device, batch_size):
    x = patches.copy()
    x[:, :, model.center_channel][hide] = np.nan
    x_t, visible_t = as_tensor(x, mean, std, device)
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            pred = model(x_t[start:start+batch_size], visible_t[start:start+batch_size])
            chunks.append(pred[:, :, model.center_channel].cpu().numpy() * std + mean)
    return np.concatenate(chunks)


def neighbor_mean_fallback(patches, hide, linear):
    if patches.shape[2] == 25:
        neighbors = patches[:, :, PATCH_3]
    elif patches.shape[2] == 9:
        neighbors = patches
    else:
        raise ValueError("Expected a 3x3 or 5x5 spatial patch")
    neighbors = np.delete(neighbors, CENTER_3, axis=2)
    counts = np.isfinite(neighbors).sum(axis=2)
    sums = np.nansum(neighbors, axis=2)
    spatial = sums / np.maximum(counts, 1)
    result = linear.copy()
    use = hide & (counts > 0)
    result[use] = spatial[use]
    return result, use


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference = args.reference.resolve()
    cache_path = reference / "prepared_data.npz"
    cache_hash = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    with np.load(cache_path) as loaded:
        data = {key: loaded[key] for key in loaded.files}
    files = discover_files(args.data_root)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to start the requested training runs")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.65, 0)
    device = torch.device("cuda:0")
    print(f"Input cache SHA256={cache_hash}; HDF dates={len(files)}; seeds={args.seeds}", flush=True)

    (output / "details").mkdir(exist_ok=True)
    patch_path = output / "details/neighborhood_windows.npz"
    if patch_path.exists():
        with np.load(patch_path) as loaded:
            patches_by_year = {key: loaded[key] for key in loaded.files}
    else:
        patches_by_year = build_patch_windows(data, files, patch_path)

    train_full = np.concatenate([patches_by_year[f"patch_{year}"] for year in TRAIN_YEARS])
    validation_full = patches_by_year["patch_2018"]
    test_full = patches_by_year["patch_2019"]
    train = train_full[:, :, PATCH_3]
    validation = validation_full[:, :, PATCH_3]
    test = test_full[:, :, PATCH_3]
    train_core = train[:, :, CENTER_3]
    mean, std = float(data["mean"]), float(data["std"])
    if not np.isfinite(train_core).any() or std <= 0:
        raise ValueError("Invalid training-only normalization")

    configuration = dict(
        reference=str(reference), cache_sha256=cache_hash, data_root=str(args.data_root.resolve()),
        hdf_files=len(files), train_years=list(TRAIN_YEARS), validation_year=2018, test_year=2019,
        train_windows=len(train), validation_windows=len(validation), test_windows=len(test),
        window_days=31, minimum_observations_per_core=5, seeds=args.seeds,
        center_channel=CENTER_3, neighborhood="3x3 training; 3x3 and 5x5 support audit on native product grid",
        loss="MSE only on artificially hidden center-pixel observations",
        train_mask="fresh random 20% of observed center values per batch",
        validation="fixed original random-20% masks, plus 1/3/7/14-day blocks",
        max_epochs=args.max_epochs, patience=args.patience, batch_size=args.batch_size,
        split_note="2019 was previously examined in earlier pilots; current comparison is exploratory",
        model_note="official ModernTCN temporal backbone; nine patch positions are input channels; no external data")
    config_path = output / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != configuration:
            raise ValueError("Existing run has a different configuration; use a new output directory")
    else:
        write_json(config_path, configuration)

    thermal_guard = InMemoryThermalGuard()
    for seed in args.seeds:
        for channels, label, source_train, source_val in (
            (1, "temporal", train[:, :, CENTER_3:CENTER_3+1], validation[:, :, CENTER_3:CENTER_3+1]),
            (9, "spatial_3x3", train, validation),
        ):
            folder = output / "details" / f"{label}_seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            existing = load_completed_training(folder, channels, device, args.patience, args.max_epochs)
            if existing is None:
                model, history, best_epoch = fit_model(
                    source_train, source_val, data["random_mask_2018"][..., 0], mean, std,
                    folder, seed, max_epochs=args.max_epochs, patience=args.patience,
                    batch_size=args.batch_size, device=device, channels=channels,
                    thermal_guard=thermal_guard, suite_output=output)
            else:
                model, history, best_epoch = existing
                print(f"Reusing completed checkpoint {folder.name}; best_epoch={best_epoch}", flush=True)
            write_json(folder / "completed.json", dict(best_epoch=best_epoch, epochs_completed=len(history),
                       final_train_loss=history[-1]["train_loss"],
                       best_validation_mae=min(r["validation_mae"] for r in history)))
            del model
            gc.collect()
            torch.cuda.empty_cache()

    # Evaluate only after all validation-selected checkpoints are fixed.
    write_json(output / "run_status.json", dict(stage="evaluating", completed_training_runs=len(args.seeds)*2))
    from report_fy3c_spatiotemporal_pilot import run_report
    run_report(output, reference, args.data_root)
    write_json(output / "run_status.json", dict(stage="completed", completed_training_runs=len(args.seeds)*2,
               note="No hardware telemetry files generated"))
    print(f"Completed. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
