"""Train/evaluate a small, temporally held-out FY-3C SAITS imputation pilot.

Each sample is one pixel's 31-day VSM series. This first experiment uses no
external products and no neighboring pixels.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(r"D:\风云数据\FY-3C_VSM")
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "archive/01_早期模型实验/fy3c_saits_pilot"
DATE_PATTERN = re.compile(r"_(\d{8})_")
GRID_SHAPE = (586, 1383)
TRAIN_YEARS = (2014, 2015, 2016, 2017)
VALIDATION_YEAR = 2018
TEST_YEAR = 2019


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--window", type=int, default=31)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--max-pixels", type=int, default=4096)
    parser.add_argument("--min-train-days", type=int, default=100)
    parser.add_argument("--min-window-observations", type=int, default=5)
    parser.add_argument("--samples-per-train-year", type=int, default=2000)
    parser.add_argument("--eval-samples", type=int, default=2000)
    parser.add_argument("--mask-rate", type=float, default=0.2)
    parser.add_argument("--block-gap-days", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261026)
    return parser.parse_args()


def dates_for_year(year: int) -> list[date]:
    first = date(year, 1, 1)
    count = (date(year + 1, 1, 1) - first).days
    return [first + timedelta(days=offset) for offset in range(count)]


def discover_files(root: Path) -> dict[date, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"FY-3C data directory not found: {root}")
    files: dict[date, Path] = {}
    for path in sorted(root.rglob("*.HDF")):
        match = DATE_PATTERN.search(path.name)
        if not match:
            continue
        token = match.group(1)
        current = date(int(token[:4]), int(token[4:6]), int(token[6:8]))
        if 2014 <= current.year <= 2019:
            if current in files:
                raise ValueError(f"Duplicate FY file for {current}: {files[current]} and {path}")
            files[current] = path
    if not files:
        raise FileNotFoundError(f"No dated FY-3C HDF files found under {root}")
    return files


def make_spatial_candidates(
    shape: tuple[int, int], block: int, rng: np.random.Generator
) -> np.ndarray:
    rows, cols = shape
    candidates = []
    for row0 in range(0, rows, block):
        for col0 in range(0, cols, block):
            row = int(rng.integers(row0, min(row0 + block, rows)))
            col = int(rng.integers(col0, min(col0 + block, cols)))
            candidates.append(row * cols + col)
    return np.asarray(candidates, dtype=np.int64)


def metadata_value(dataset: h5py.Dataset, name: str) -> np.ndarray:
    if name not in dataset.attrs:
        raise ValueError(f"{dataset.name} has no required HDF attribute {name}")
    return np.asarray(dataset.attrs[name]).reshape(-1)


def read_sampled_series(
    files: dict[date, Path],
    data_root: Path,
    rng: np.random.Generator,
) -> tuple[list[date], np.ndarray, np.ndarray, dict[int, dict[str, float | int]]]:
    all_dates = [
        date(2014, 1, 1) + timedelta(days=i)
        for i in range((date(2020, 1, 1) - date(2014, 1, 1)).days)
    ]
    candidate_flat = make_spatial_candidates(GRID_SHAPE, 6, rng)
    series = np.full((len(all_dates), candidate_flat.size), np.nan, dtype=np.float32)
    date_index = {current: i for i, current in enumerate(all_dates)}
    daily_coverage: dict[int, list[float]] = {year: [] for year in range(2014, 2020)}
    present_by_year = {year: 0 for year in range(2014, 2020)}
    started = time.time()
    sorted_files = sorted(files.items())
    log(
        f"Reading {len(sorted_files)} files; timeline={len(all_dates)} dates; "
        f"spatially stratified candidate pixels={candidate_flat.size:,}."
    )

    for file_number, (current, path) in enumerate(sorted_files, 1):
        with h5py.File(path, "r") as hdf:
            if "VSM_A" not in hdf or "VSM_D" not in hdf:
                raise ValueError(f"Missing VSM_A/VSM_D in {path}")
            a_ds, d_ds = hdf["VSM_A"], hdf["VSM_D"]
            if a_ds.shape != GRID_SHAPE or d_ds.shape != GRID_SHAPE:
                raise ValueError(f"Unexpected grid shape in {path}: {a_ds.shape}, {d_ds.shape}")

            a_raw, d_raw = a_ds[:], d_ds[:]
            a_fill = metadata_value(a_ds, "FillValue")[0]
            d_fill = metadata_value(d_ds, "FillValue")[0]
            a_range = metadata_value(a_ds, "valid_range")
            d_range = metadata_value(d_ds, "valid_range")
            a_slope = float(metadata_value(a_ds, "Slope")[0])
            d_slope = float(metadata_value(d_ds, "Slope")[0])
            a_intercept = float(metadata_value(a_ds, "Intercept")[0])
            d_intercept = float(metadata_value(d_ds, "Intercept")[0])

            a_valid_full = (a_raw != a_fill) & (a_raw >= a_range[0]) & (a_raw <= a_range[1])
            d_valid_full = (d_raw != d_fill) & (d_raw >= d_range[0]) & (d_raw <= d_range[1])
            daily_coverage[current.year].append(float((a_valid_full | d_valid_full).mean()))
            present_by_year[current.year] += 1

            a_sample = a_raw.reshape(-1)[candidate_flat]
            d_sample = d_raw.reshape(-1)[candidate_flat]
            a_valid = (a_sample != a_fill) & (a_sample >= a_range[0]) & (a_sample <= a_range[1])
            d_valid = (d_sample != d_fill) & (d_sample >= d_range[0]) & (d_sample <= d_range[1])
            a_values = a_sample.astype(np.float32) * a_slope + a_intercept
            d_values = d_sample.astype(np.float32) * d_slope + d_intercept
            values = np.full(candidate_flat.size, np.nan, dtype=np.float32)
            only_a, only_d, both = a_valid & ~d_valid, d_valid & ~a_valid, a_valid & d_valid
            values[only_a] = a_values[only_a]
            values[only_d] = d_values[only_d]
            values[both] = (a_values[both] + d_values[both]) * 0.5
            series[date_index[current]] = values

        if file_number % 100 == 0 or file_number == len(sorted_files):
            log(
                f"HDF read {file_number}/{len(sorted_files)} "
                f"({file_number / len(sorted_files):.0%}); elapsed={time.time() - started:.1f}s; "
                f"current={path.name}"
            )

    coords = np.column_stack(np.unravel_index(candidate_flat, GRID_SHAPE)).astype(np.int16)
    for year in range(2014, 2020):
        expected = len(dates_for_year(year))
        coverage = daily_coverage[year]
        mean_coverage = f"{np.mean(coverage):.2%}" if coverage else "NA"
        log(
            f"Year {year}: files={present_by_year[year]}/{expected}; "
            f"missing_files={expected - present_by_year[year]}; "
            f"mean daily A-or-D coverage={mean_coverage}"
        )
    return all_dates, series, coords, present_by_year


def select_pixels(
    all_dates: list[date],
    series: np.ndarray,
    coords: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    years = np.asarray([current.year for current in all_dates])
    train_mask = np.isin(years, TRAIN_YEARS)
    validation_mask, test_mask = years == VALIDATION_YEAR, years == TEST_YEAR
    count_train = np.isfinite(series[train_mask]).sum(axis=0)
    count_validation = np.isfinite(series[validation_mask]).sum(axis=0)
    count_test = np.isfinite(series[test_mask]).sum(axis=0)
    # Select the training cohort using TRAIN observations only. Test/validation
    # masks and values must not influence which pixels are used to train.
    eligible = count_train >= args.min_train_days
    eligible_ids = np.flatnonzero(eligible)
    if eligible_ids.size == 0:
        raise RuntimeError("No sampled pixels meet the minimum training observation count")
    if eligible_ids.size > args.max_pixels:
        eligible_ids = np.sort(rng.choice(eligible_ids, size=args.max_pixels, replace=False))
    selected_series, selected_coords = series[:, eligible_ids], coords[eligible_ids]
    counts = {
        "candidate_pixels": int(series.shape[1]),
        "eligible_candidate_pixels": int(eligible.sum()),
        "selected_pixels": int(eligible_ids.size),
        "selected_train_valid_days_median": int(np.median(count_train[eligible_ids])),
        "selected_validation_valid_days_median": int(np.median(count_validation[eligible_ids])),
        "selected_test_valid_days_median": int(np.median(count_test[eligible_ids])),
    }
    log("Pixel selection: " + json.dumps(counts, ensure_ascii=False))
    return selected_series, selected_coords, counts


def year_window_candidates(
    all_dates: list[date],
    series: np.ndarray,
    year: int,
    window: int,
    stride: int,
    min_observations: int,
) -> tuple[np.ndarray, np.ndarray]:
    year_positions = np.flatnonzero(np.asarray([d.year == year for d in all_dates]))
    if year_positions.size < window:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    first, last = int(year_positions[0]), int(year_positions[-1])
    starts, pixels = [], []
    for start in range(first, last - window + 2, stride):
        valid_count = np.isfinite(series[start : start + window]).sum(axis=0)
        eligible_pixels = np.flatnonzero(valid_count >= min_observations)
        if eligible_pixels.size:
            starts.append(np.full(eligible_pixels.size, start, dtype=np.int32))
            pixels.append(eligible_pixels.astype(np.int32))
    if not starts:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(starts), np.concatenate(pixels)


def draw_windows(
    series: np.ndarray,
    coords: np.ndarray,
    starts: np.ndarray,
    pixels: np.ndarray,
    maximum: int,
    window: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, np.ndarray], int]:
    candidate_count = int(starts.size)
    if candidate_count == 0:
        raise RuntimeError("No windows satisfy the minimum valid-observation threshold")
    if candidate_count > maximum:
        chosen = rng.choice(candidate_count, size=maximum, replace=False)
        starts, pixels = starts[chosen], pixels[chosen]
    offsets = np.arange(window, dtype=np.int32)
    x_ori = series[starts[:, None] + offsets[None, :], pixels[:, None]][..., None].astype(np.float32)
    metadata = {
        "starts": starts.copy(),
        "pixels": pixels.copy(),
        "rows": coords[pixels, 0].copy(),
        "cols": coords[pixels, 1].copy(),
    }
    return x_ori, metadata, candidate_count


def make_random_mask(
    x_ori: np.ndarray, rate: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    x = x_ori.copy()
    hidden = np.zeros(x_ori.shape, dtype=bool)
    for sample in range(x_ori.shape[0]):
        valid_steps = np.flatnonzero(np.isfinite(x_ori[sample, :, 0]))
        if valid_steps.size < 2:
            continue
        number_to_hide = min(valid_steps.size - 1, max(1, int(round(valid_steps.size * rate))))
        chosen = rng.choice(valid_steps, size=number_to_hide, replace=False)
        x[sample, chosen, 0] = np.nan
        hidden[sample, chosen, 0] = True
    return x, hidden


def make_block_mask(
    x_ori: np.ndarray, gap_days: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if gap_days >= x_ori.shape[1]:
        raise ValueError("block-gap-days must be shorter than the model window")
    start = (x_ori.shape[1] - gap_days) // 2
    end = start + gap_days
    x, hidden = x_ori.copy(), np.zeros(x_ori.shape, dtype=bool)
    hidden[:, start:end, :] = np.isfinite(x_ori[:, start:end, :])
    x[hidden] = np.nan
    keep = (hidden.reshape(hidden.shape[0], -1).any(axis=1)
            & np.isfinite(x).reshape(x.shape[0], -1).any(axis=1))
    return x[keep], hidden[keep], x_ori[keep], keep


def normalize(array: np.ndarray, mean: float, std: float) -> np.ndarray:
    return ((array - mean) / std).astype(np.float32)


def linear_interpolation(x: np.ndarray) -> np.ndarray:
    result = np.full(x.shape, np.nan, dtype=np.float32)
    steps = np.arange(x.shape[1])
    for sample in range(x.shape[0]):
        valid = np.isfinite(x[sample, :, 0])
        if valid.any():
            result[sample, :, 0] = np.interp(steps, steps[valid], x[sample, valid, 0])
    return result


def metric_record(
    scenario: str,
    method: str,
    prediction: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
) -> dict[str, str | int | float]:
    valid = mask & np.isfinite(prediction) & np.isfinite(truth)
    predicted, observed = prediction[valid].astype(np.float64), truth[valid].astype(np.float64)
    if predicted.size == 0:
        return {
            "scenario": scenario, "method": method, "n": 0, "mae": float("nan"),
            "rmse": float("nan"), "bias": float("nan"), "pearson": float("nan"),
            "out_of_physical_range_pct": float("nan"), "prediction_coverage": 0.0,
        }
    error = predicted - observed
    correlation = (
        float(np.corrcoef(predicted, observed)[0, 1])
        if predicted.size > 1 and np.std(predicted) > 0 and np.std(observed) > 0
        else float("nan")
    )
    return {
        "scenario": scenario, "method": method, "n": int(predicted.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)), "pearson": correlation,
        "out_of_physical_range_pct": float(np.mean((predicted < 0) | (predicted > 1)) * 100),
        "prediction_coverage": float(valid.sum() / mask.sum()) if mask.any() else 0.0,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_natural_gap_demo(model, series, all_dates, coords, args, output_dir, mean, std):
    """Fill existing 2019 gaps in a deterministic 64-pixel demonstration."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(args.seed + 1)
    pixels = np.sort(rng.choice(series.shape[1], size=min(64, series.shape[1]), replace=False))
    positions = np.flatnonzero(np.array([d.year == TEST_YEAR for d in all_dates]))
    original = series[positions][:, pixels].copy()
    dates = np.array([all_dates[i].isoformat() for i in positions])
    sums = np.zeros(original.shape, dtype=np.float64)
    counts = np.zeros(original.shape, dtype=np.uint16)
    starts = list(range(0, len(positions) - args.window + 1, args.stride))
    starts.append(len(positions) - args.window)
    for start in sorted(set(starts)):
        chunk = original[start:start + args.window]
        supported = np.isfinite(chunk).sum(axis=0) >= args.min_window_observations
        if not supported.any():
            continue
        x = normalize(chunk[:, supported].T[..., None], mean, std)
        prediction = model.impute({"X": x})[:, :, 0].T * std + mean
        columns = np.flatnonzero(supported)
        view = np.ix_(np.arange(start, start + args.window), columns)
        sums[view] += prediction
        counts[view] += 1
    filled = original.copy()
    target = ~np.isfinite(original) & (counts > 0)
    filled[target] = (sums[target] / counts[target]).astype(np.float32)
    flags = np.zeros(original.shape, dtype=np.uint8)
    flags[np.isfinite(original)] = 1
    flags[target] = 2
    np.savez_compressed(
        output_dir / "natural_gap_demo_2019.npz",
        dates=dates, original_vsm=original, filled_vsm=filled, source_flag=flags,
        prediction_window_count=counts, rows=coords[pixels, 0], cols=coords[pixels, 1],
        units=np.array("cm3/cm3"),
    )
    log(f"Natural-gap demo: {len(pixels)} sampled pixels; observed={int((flags == 1).sum()):,}; "
        f"new temporal estimates={int((flags == 2).sum()):,}; unsupported={int((flags == 0).sum()):,}")
    render_natural_gap_demo(
        original, filled, flags, coords[pixels], output_dir / "natural_gap_demo_2019.png"
    )
    return dict(pixels=len(pixels), observed=int((flags == 1).sum()),
                filled=int((flags == 2).sum()), unresolved=int((flags == 0).sum()))


def render_natural_gap_demo(original, filled, flags, coordinates, path):
    import matplotlib.pyplot as plt

    chosen = np.linspace(0, original.shape[1] - 1, min(4, original.shape[1]), dtype=int)
    figure, axes = plt.subplots(len(chosen), 1, figsize=(12, 3*len(chosen)), squeeze=False,
                                constrained_layout=True)
    day = np.arange(original.shape[0])
    for ax, i in zip(axes[:, 0], chosen):
        observed, imputed = flags[:, i] == 1, flags[:, i] == 2
        ax.plot(day, filled[:, i], color="#db7842", linewidth=0.8, label="Observed + SAITS")
        ax.scatter(day[observed], original[observed, i], s=9, color="#176998", label="FY observations")
        ax.scatter(day[imputed], filled[imputed, i], s=9, color="#db7842", label="Natural gaps filled")
        row, col = coordinates[i]
        ax.set(title=f"2019 native row={row}, col={col}; "
               f"observed={observed.sum()}, filled={imputed.sum()}, unresolved={(flags[:, i] == 0).sum()}",
               xlabel="Day index in 2019 (0 = Jan 1)", ylabel="VSM (cm3/cm3)")
        ax.set_xlim(0, original.shape[0] - 1)
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_learning_curve(model, output_dir):
    import matplotlib.pyplot as plt

    rows = model.history
    figure, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot([r["epoch"] for r in rows], [r["val_mae_cm3_cm3"] for r in rows],
            marker="o", label="2018 validation MAE")
    ax.plot([r["epoch"] for r in rows], [r["val_rmse_cm3_cm3"] for r in rows],
            marker="s", label="2018 validation RMSE")
    ax.axvline(model.best_epoch, color="#999999", linestyle="--", label="Selected checkpoint")
    ax.set(xlabel="Epoch", ylabel="Error (cm3/cm3)", title="SAITS held-out validation")
    ax.grid(alpha=0.2)
    ax.legend()
    figure.savefig(output_dir / "learning_curve.png", dpi=180)
    plt.close(figure)


def save_figures(
    output_dir: Path,
    test_truth: np.ndarray,
    random_mask: np.ndarray,
    random_prediction: np.ndarray,
    random_linear: np.ndarray,
    metadata: dict[str, np.ndarray],
    seed: int,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # All plot arguments are physical VSM, not normalized model inputs.
    truth, pred, linear = test_truth, random_prediction, random_linear
    displayed = np.concatenate([a[random_mask] for a in (truth, pred, linear)])
    lower, upper = float(displayed.min()), float(displayed.max())
    margin = max(0.01, 0.04 * (upper - lower))
    limits = (min(0.0, lower) - margin, upper + margin)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, values, title in (
        (axes[0], pred, "SAITS"),
        (axes[1], linear, "Linear interpolation"),
    ):
        ax.scatter(truth[random_mask], values[random_mask], s=8, alpha=0.35, color="#0d7c66")
        ax.plot(limits, limits, color="#c44e52", linewidth=1.2)
        ax.axhline(0, color="#999999", linewidth=0.7, linestyle="--")
        ax.set(
            xlim=limits, ylim=limits, xlabel="Hidden FY-3C VSM (cm3/cm3)",
            ylabel="Imputed VSM (cm3/cm3)", title=title,
        )
        ax.grid(alpha=0.2)
    scatter_path = output_dir / "test_random_mask_scatter.png"
    figure.savefig(scatter_path, dpi=180)
    plt.close(figure)

    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(random_mask.reshape(random_mask.shape[0], -1).sum(axis=1) >= 2)
    chosen = rng.choice(eligible, size=min(4, eligible.size), replace=False) if eligible.size else np.empty(0, int)
    figure, axes = plt.subplots(
        max(1, len(chosen)), 1, figsize=(12, 2.8 * max(1, len(chosen))),
        squeeze=False, constrained_layout=True,
    )
    for ax, sample in zip(axes[:, 0], chosen):
        steps = np.arange(test_truth.shape[1])
        valid = np.isfinite(test_truth[sample, :, 0])
        hidden = random_mask[sample, :, 0]
        ax.plot(steps[valid], truth[sample, valid, 0], color="#777777", linewidth=1,
                label="FY-3C observed truth")
        ax.scatter(steps[valid & ~hidden], truth[sample, valid & ~hidden, 0],
                   s=18, color="#0072b2", label="Input observations")
        ax.scatter(steps[hidden], truth[sample, hidden, 0], marker="x", s=24,
                   color="#e69f00", label="Artificially hidden truth")
        ax.scatter(steps[hidden], pred[sample, hidden, 0], marker="o", s=18,
                   color="#cc3311", label="SAITS estimate")
        start_date = metadata["start_dates"][sample]
        row, col = int(metadata["rows"][sample]), int(metadata["cols"][sample])
        ax.set(
            title=f"2019 window {start_date}; native row={row}, col={col}",
            xlabel="Day in 31-day window", ylabel="VSM (cm3/cm3)", ylim=(0, 1),
        )
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", ncol=2, fontsize=8)
    if not chosen.size:
        axes[0, 0].text(0.5, 0.5, "No test sample had two hidden values", ha="center", va="center")
    examples_path = output_dir / "test_random_mask_examples.png"
    figure.savefig(examples_path, dpi=180)
    plt.close(figure)
    return scatter_path, examples_path


def main() -> None:
    args = parse_args()
    if (args.window < 5 or args.stride < 1 or not 0 < args.mask_rate < 1
            or args.epochs < 1 or args.batch_size < 1 or args.max_pixels < 1
            or args.samples_per_train_year < 1 or args.eval_samples < 1
            or args.min_window_observations < 2):
        raise ValueError("window, stride, and mask-rate values are invalid")
    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / time.strftime("run_%Y%m%d_%H%M%S")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "run_config.json").exists():
        raise FileExistsError(f"Output directory already contains an experiment: {output_dir}")
    (output_dir / "checkpoints").mkdir(exist_ok=True)

    import torch
    import matplotlib
    from fy3c_saits_training import SAITSPilot as SAITS
    matplotlib.use("Agg")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.65, 0)
        device = "cuda:0"
        log(
            f"GPU enabled: {torch.cuda.get_device_name(0)}; total memory="
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB"
        )
    else:
        device = "cpu"
        log("CUDA is unavailable; training will run on CPU")
    log(
        f"Python/PyTorch/Matplotlib: {sys.version.split()[0]} / "
        f"{torch.__version__} / {matplotlib.__version__}; original SAITS source"
    )
    log(f"Output directory: {output_dir}")

    rng = np.random.default_rng(args.seed)
    files = discover_files(args.data_root)
    log(f"Found {len(files)} unique daily HDF files under {args.data_root}")
    inventory = {}
    for year in range(2014, 2020):
        expected = dates_for_year(year)
        inventory[str(year)] = dict(
            expected_days=len(expected), available_files=sum(d in files for d in expected),
            missing_dates=[d.isoformat() for d in expected if d not in files],
        )
    (output_dir / "data_inventory.json").write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    all_dates, candidate_series, candidate_coords, present_by_year = read_sampled_series(
        files, args.data_root, rng
    )
    series, coords, pixel_summary = select_pixels(
        all_dates, candidate_series, candidate_coords, args, rng
    )
    del candidate_series, candidate_coords
    np.savez_compressed(
        output_dir / "selected_pixels.npz", rows=coords[:, 0], cols=coords[:, 1]
    )

    date_text = np.asarray([d.isoformat() for d in all_dates])
    year_samples: dict[int, tuple[np.ndarray, dict[str, np.ndarray], int]] = {}
    for year in (*TRAIN_YEARS, VALIDATION_YEAR, TEST_YEAR):
        starts, pixels = year_window_candidates(
            all_dates, series, year, args.window,
            args.stride if year in TRAIN_YEARS else args.window,
            args.min_window_observations,
        )
        cap = args.samples_per_train_year if year in TRAIN_YEARS else args.eval_samples
        x_ori, metadata, available = draw_windows(
            series, coords, starts, pixels, cap, args.window, rng
        )
        metadata["start_dates"] = date_text[metadata["starts"]]
        year_samples[year] = (x_ori, metadata, available)
        log(
            f"Window sampling {year}: candidates={available:,}; selected={x_ori.shape[0]:,}; "
            f"each window has >= {args.min_window_observations} observed VSM values"
        )

    train_ori = np.concatenate([year_samples[year][0] for year in TRAIN_YEARS], axis=0)
    train_mean, train_std = float(np.nanmean(train_ori)), float(np.nanstd(train_ori))
    if not np.isfinite(train_std) or train_std <= 0:
        raise RuntimeError("Training VSM variance is zero or invalid")
    log(f"Training-only normalization: mean={train_mean:.5f}, std={train_std:.5f} cm3/cm3")

    train_norm = normalize(train_ori, train_mean, train_std)
    val_ori = year_samples[VALIDATION_YEAR][0]
    val_norm = normalize(val_ori, train_mean, train_std)
    val_x, _ = make_random_mask(val_norm, args.mask_rate, rng)
    test_ori, test_meta, _ = year_samples[TEST_YEAR]
    test_norm = normalize(test_ori, train_mean, train_std)
    test_x, test_hidden = make_random_mask(test_norm, args.mask_rate, rng)

    config = {
        "data_root": str(args.data_root),
        "output_dir": str(output_dir),
        "available_files_by_year": present_by_year,
        "split": {"train": list(TRAIN_YEARS), "validation": VALIDATION_YEAR, "test": TEST_YEAR},
        "input_definition": "daily VSM; average both valid orbits, otherwise use the single valid orbit",
        "grid_shape": GRID_SHAPE,
        "window_days": args.window,
        "window_stride_days": args.stride,
        "minimum_observations_per_window": args.min_window_observations,
        "minimum_pixel_observations": {"train": args.min_train_days},
        "selected_pixel_summary": pixel_summary,
        "selected_windows": {
            str(year): int(values[0].shape[0]) for year, values in year_samples.items()
        },
        "artificial_training_mask_rate": args.mask_rate,
        "test_block_gap_days": args.block_gap_days,
        "seed": args.seed,
        "device": device,
        "model": {
            "name": "Original SAITS", "n_layers": 2, "d_model": 32,
            "n_heads": 2, "d_k": 16, "d_v": 16, "d_ffn": 64,
            "dropout": 0.1, "batch_size": args.batch_size,
            "epochs": args.epochs, "patience": args.patience,
        },
        "training_normalization": {"mean": train_mean, "std": train_std},
        "upstream": {"repository": "https://github.com/WenjieDu/SAITS",
                     "commit": "660b87f19c1277065f314f24134f646229e89ca9",
                     "license": "MIT"},
        "versions": {"python": sys.version, "torch": torch.__version__,
                     "numpy": np.__version__, "h5py": h5py.__version__,
                     "matplotlib": matplotlib.__version__},
        "evaluation_windows": "non-overlapping within each held-out year",
        "masking": "fresh training masks per batch, fixed independent validation/test masks",
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log("Training config saved to run_config.json")

    model = SAITS(
        n_steps=args.window, n_features=1, n_layers=2, d_model=32,
        n_heads=2, d_k=16, d_v=16, d_ffn=64, dropout=0.1,
        batch_size=args.batch_size, epochs=args.epochs, patience=args.patience,
        device=device, saving_path=str(output_dir / "checkpoints"),
        model_saving_strategy="best", verbose=True,
        mask_rate=args.mask_rate, seed=args.seed,
    )
    model.normalization_std, model.normalization_mean = train_std, train_mean
    log(
        f"Training begins: train={train_norm.shape[0]:,}, validation={val_x.shape[0]:,}, "
        f"batch={args.batch_size}, window={args.window} days, max epochs={args.epochs}."
    )
    training_started = time.time()
    model.fit({"X": train_norm}, {"X": val_x, "X_ori": val_norm})
    training_seconds = time.time() - training_started
    if torch.cuda.is_available():
        log(
            f"GPU peak allocated memory={torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB; "
            f"current allocated={torch.cuda.memory_allocated() / 1024**3:.2f} GiB"
        )
    log(f"Training finished in {training_seconds / 60:.1f} minutes")
    save_learning_curve(model, output_dir)

    random_prediction_norm = model.impute({"X": test_x})
    random_prediction = random_prediction_norm * train_std + train_mean
    test_x_physical = test_ori.copy()
    test_x_physical[test_hidden] = np.nan
    random_scenario = f"random_{args.mask_rate:.0%}"
    records = [
        metric_record(random_scenario, "SAITS", random_prediction, test_ori, test_hidden),
        metric_record(
            random_scenario, "linear_interpolation",
            linear_interpolation(test_x_physical), test_ori, test_hidden,
        ),
    ]

    block_x, block_mask, block_ori, block_keep = make_block_mask(test_norm, args.block_gap_days)
    block_prediction_norm = model.impute({"X": block_x})
    block_prediction = block_prediction_norm * train_std + train_mean
    block_truth = block_ori * train_std + train_mean
    block_input = block_truth.copy()
    block_input[block_mask] = np.nan
    records.extend([
        metric_record(
            f"central_{args.block_gap_days}day_gap", "SAITS",
            block_prediction, block_truth, block_mask,
        ),
        metric_record(
            f"central_{args.block_gap_days}day_gap", "linear_interpolation",
            linear_interpolation(block_input), block_truth, block_mask,
        ),
    ])
    write_csv(output_dir / "test_metrics.csv", records)
    log("Test metrics: " + json.dumps(records, ensure_ascii=False))

    scatter_path, examples_path = save_figures(
        output_dir, test_ori, test_hidden, random_prediction,
        linear_interpolation(test_x_physical), test_meta, args.seed,
    )
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        test_truth=test_ori, test_input=test_x_physical, random_mask=test_hidden,
        random_prediction=random_prediction,
        rows=test_meta["rows"], cols=test_meta["cols"],
        window_start_dates=test_meta["start_dates"],
        block_truth=block_truth, block_mask=block_mask,
        block_prediction=block_prediction, units=np.array("cm3/cm3"),
        block_original_sample_indices=np.flatnonzero(block_keep),
    )
    demo_summary = save_natural_gap_demo(
        model, series, all_dates, coords, args, output_dir, train_mean, train_std
    )
    (output_dir / "natural_gap_demo_summary.json").write_text(
        json.dumps(demo_summary, indent=2), encoding="utf-8"
    )

    report = [
        "# FY-3C SAITS 首轮试验",
        "",
        "本试验将 FY-3C 升轨和降轨合成为日尺度 VSM：两轨都有效时取均值，单轨有效时取该轨。每个样本是一个像元的连续时间序列，模型仅使用 31 天时间窗口，不使用 ERA5 等外部数据，也不把相邻像元作为输入。",
        "",
        f"- 数据目录：{args.data_root}",
        f"- 时间划分：训练 {', '.join(map(str, TRAIN_YEARS))}；验证 {VALIDATION_YEAR}；测试 {TEST_YEAR}。缺失文件日期保留为空值。",
        f"- 网格：{GRID_SHAPE[0]} × {GRID_SHAPE[1]}；空间分层候选像元 {pixel_summary['candidate_pixels']:,}；最终抽样 {pixel_summary['selected_pixels']:,}。",
        f"- 窗口：{args.window} 天，步长 {args.stride} 天；训练遮挡比例 {args.mask_rate:.0%}；连续缺口测试 {args.block_gap_days} 天。",
        f"- 训练时长：{training_seconds / 60:.1f} 分钟；计算设备：{device}。",
        "",
        "## 测试指标",
        "",
        "| 场景 | 方法 | 样本数 | MAE | RMSE | Bias | Pearson | 预测超出 0–1 比例 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        report.append(
            f"| {row['scenario']} | {row['method']} | {row['n']:,} | {row['mae']:.5f} | "
            f"{row['rmse']:.5f} | {row['bias']:.5f} | {row['pearson']:.4f} | "
            f"{row['out_of_physical_range_pct']:.2f}% |"
        )
    random_saits, random_linear, block_saits, block_linear = records
    random_delta = (random_saits["rmse"] / random_linear["rmse"] - 1) * 100
    block_delta = (block_saits["rmse"] / block_linear["rmse"] - 1) * 100
    report.extend([
        "",
        "## 首轮结果解读",
        "",
        f"模型完成{len(model.history)}轮训练，按2018年验证MAE选择第{model.best_epoch}轮；2019测试没有参与选模。相对线性插值，SAITS在随机遮挡测试中的RMSE变化为{random_delta:+.2f}%，连续7天缺口中的RMSE变化为{block_delta:+.2f}%（正值表示更差，负值表示更好）。这只是单次种子和当前样本设置的初步结果，不能据此认定存在稳健优势。",
        "",
        f"SAITS随机遮挡预测中有{random_saits['out_of_physical_range_pct']:.2f}%超出HDF标注的0–1范围，连续缺口预测中为{block_saits['out_of_physical_range_pct']:.2f}%。预测未裁剪，后续需要考虑输出约束并单独评估干端误差。",
        "",
        "这里的总体Pearson是把被隐藏的像元日期预测值和对应FY观测值汇总后的相关性，包含像元间干湿差异，不能作为逐像元时间变化精度的证明。MAE、RMSE单位均为cm³/cm³；Bias定义为预测减FY观测。",
        "",
        "验证、测试按31天不重叠完整窗口抽样，2019候选完整窗口覆盖1月1日至12月7日；其余年末日期未进入人工遮挡计分。实际缺失示例另覆盖2019完整365天。",
    ])
    report.extend([
        "",
        "误差只在被人为遮挡且原本有有效 VSM 的位置计算；因此指标表示恢复 FY-3C 观测的能力，不是相对地面真值的精度。随机遮挡和连续缺口代表不同任务。预测值未裁剪到 0–1，超范围比例单独报告。",
        "",
        "## 结果边界",
        "",
        "这是时间序列填补实验，不使用空间邻域。因此它不能证明单日成片空间缺测可被填补；某像元所有年份都无有效观测时，也没有该像元自身的时间信息可供模型利用。2019 年留出测试也不能代表 2020 年以后多年外推能力。",
        "",
        f"- 随机遮挡散点图：{scatter_path.name}",
        f"- 测试序列示例：{examples_path.name}",
        "- 配置：run_config.json；训练日志：training.log；逐轮指标：epoch_metrics.csv；运行状态：status.json；最佳权重：checkpoints/best_model.pt。",
        "- 实际缺失填补示例：natural_gap_demo_2019.png / .npz，在固定抽样的64个像元上填补2019年原有缺失；原始有效观测保留，source_flag为1表示原始观测、2表示模型时间填补、0表示无足够时间上下文。真实缺失值没有真值，因此不计算这些位置的误差。",
        f"- 实际缺失示例统计：{demo_summary}。多个有效窗口对同一个缺失位置的估计取均值；未裁剪预测值。",
        "",
    ])
    (output_dir / "试验结果说明.md").write_text("\n".join(report), encoding="utf-8")
    model._status("completed", artifacts=str(output_dir))
    log(f"Artifacts saved: {output_dir}")
    log(f"Report: {output_dir / '试验结果说明.md'}")


if __name__ == "__main__":
    main()
