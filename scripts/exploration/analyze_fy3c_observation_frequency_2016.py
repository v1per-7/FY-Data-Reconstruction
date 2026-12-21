# -*- coding: utf-8 -*-
"""Count 2016 FY-3C ascending/descending valid observations per grid cell."""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path
import re
import sys
import zipfile

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATE_PATTERN = re.compile(r"_(\d{8})_")
COUNT_FIELDS = ("ascending", "descending", "both", "union", "ascending_only", "descending_only")


def year_dates(year: int) -> list[date]:
    start = date(year, 1, 1)
    return [start + timedelta(days=i) for i in range((date(year + 1, 1, 1) - start).days)]


def discover_files(directory: Path, dates: list[date]) -> dict[date, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"FY 数据目录不存在：{directory}")
    expected = set(dates)
    files: dict[date, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".hdf":
            continue
        match = DATE_PATTERN.search(path.name)
        if not match:
            continue
        current = date(int(match[1][:4]), int(match[1][4:6]), int(match[1][6:]))
        if current not in expected:
            continue
        if current in files:
            raise ValueError(f"{current} 存在重复文件：{files[current]} / {path}")
        files[current] = path
    if not files:
        raise FileNotFoundError(f"未找到 {dates[0].year} 年 FY 日文件")
    return files


def decode_valid(dataset: h5py.Dataset) -> tuple[np.ndarray, np.ndarray]:
    raw = dataset[:]
    attrs = dataset.attrs
    for name in ("FillValue", "valid_range", "Slope", "Intercept"):
        if name not in attrs:
            raise ValueError(f"{dataset.name} 缺少属性 {name}")
    fill = np.asarray(attrs["FillValue"]).reshape(-1)[0]
    lower, upper = np.asarray(attrs["valid_range"]).reshape(-1)
    slope = float(np.asarray(attrs["Slope"]).reshape(-1)[0])
    intercept = float(np.asarray(attrs["Intercept"]).reshape(-1)[0])
    valid = (raw != fill) & (raw >= lower) & (raw <= upper)
    values = raw.astype(np.float64) * slope + intercept
    valid &= np.isfinite(values)
    return values, valid


class SavedMaskStream:
    """Stream compressed Boolean arrays from the existing NPZ without loading all days."""

    def __init__(self, path: Path, dates: list[date], shape: tuple[int, int]):
        self.path, self.dates, self.shape = path, dates, shape
        self.stack = ExitStack()

    def __enter__(self):
        try:
            archive = self.stack.enter_context(zipfile.ZipFile(self.path))
            with archive.open("dates.npy") as handle:
                stored_dates = np.lib.format.read_array(handle, allow_pickle=False)
            if stored_dates.tolist() != [current.isoformat() for current in self.dates]:
                raise ValueError("掩膜日期必须完整对应目标年度")
            self.streams = []
            for name in ("mask_a.npy", "mask_d.npy"):
                handle = self.stack.enter_context(archive.open(name))
                version = np.lib.format.read_magic(handle)
                if version == (1, 0):
                    header = np.lib.format.read_array_header_1_0(handle)
                elif version == (2, 0):
                    header = np.lib.format.read_array_header_2_0(handle)
                else:
                    raise ValueError(f"不支持 NPY 掩膜版本 {version}")
                stored_shape, fortran_order, dtype = header
                if (stored_shape != (len(self.dates), *self.shape)
                        or fortran_order or dtype != np.dtype(bool)):
                    raise ValueError(f"掩膜格式或网格不一致：{name}, {header}")
                self.streams.append(handle)
            self.bytes_per_day = int(np.prod(self.shape))
            return self
        except Exception:
            self.stack.close()
            raise

    def next_day(self) -> tuple[np.ndarray, np.ndarray]:
        masks = []
        for handle in self.streams:
            block = handle.read(self.bytes_per_day)
            if len(block) != self.bytes_per_day:
                raise ValueError("NPZ 掩膜内容不完整")
            masks.append(np.frombuffer(block, dtype=bool).reshape(self.shape))
        return masks[0], masks[1]

    def __exit__(self, *args):
        self.stack.close()


def count_summary(values: np.ndarray, available_days: int) -> dict[str, float | int]:
    observed = values[values > 0]
    if not observed.size:
        return {"grid_cells": int(values.size), "observed_cells": 0, "observed_percent": 0.0,
                "mean_count_all_grid_cells": 0.0, "mean_observed": np.nan, "median_observed": np.nan,
                "p25_observed": np.nan, "p75_observed": np.nan, "max": 0,
                "mean_observed_frequency_percent": np.nan}
    p25, median, p75 = np.percentile(observed, [25, 50, 75])
    return {"grid_cells": int(values.size), "observed_cells": int(observed.size),
            "observed_percent": observed.size / values.size * 100,
            "mean_count_all_grid_cells": float(values.mean()), "mean_observed": float(observed.mean()),
            "median_observed": float(median), "p25_observed": float(p25),
            "p75_observed": float(p75), "max": int(values.max()),
            "mean_observed_frequency_percent": float(observed.mean() / available_days * 100)}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_outputs(counts: dict[str, np.ndarray], output: Path, dates: list[date], files: dict[date, Path], shape: tuple[int, int]) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    npz_path = output / "fy3c_2016_observation_counts.npz"
    np.savez_compressed(npz_path, dates=np.array([d.isoformat() for d in dates if d in files]),
                        available_days=np.array(len(files)), **{f"{k}_count": v for k, v in counts.items()})
    rows = []
    for name, array in counts.items():
        stats = count_summary(array, len(files))
        rows.append({"metric": name, "valid_day_definition": {
            "ascending": "升轨有效", "descending": "降轨有效", "both": "升降轨同日均有效",
            "union": "至少一轨有效", "ascending_only": "仅升轨有效", "descending_only": "仅降轨有效",
        }[name], **stats})
    summary_path = output / "observation_count_summary.csv"
    write_csv(summary_path, rows)

    threshold_rows = []
    any_union_cells = int(np.count_nonzero(counts["union"]))
    for threshold in (1, 5, 10, 20, 30, 60, 90, 180):
        for name in ("ascending", "descending", "both", "union"):
            array = counts[name]
            n = int(np.count_nonzero(array >= threshold))
            metric_observed_cells = int(np.count_nonzero(array))
            threshold_rows.append({"metric": name, "threshold_days": threshold,
                                   "grid_cells": int(array.size), "cells_at_or_above": n,
                                   "percent_of_all_grid": n / array.size * 100,
                                   "percent_of_any_union_cells": n / any_union_cells * 100 if any_union_cells else 0.0,
                                   "percent_of_metric_observed_cells": n / metric_observed_cells * 100 if metric_observed_cells else 0.0,
                                   "available_days": len(files)})
    threshold_path = output / "observation_count_thresholds.csv"
    write_csv(threshold_path, threshold_rows)

    row_band_rows = []
    row_edges = np.linspace(0, shape[0], 11, dtype=int)
    for band_index, (start, stop) in enumerate(zip(row_edges[:-1], row_edges[1:])):
        for name in COUNT_FIELDS:
            arr = counts[name][start:stop]
            observed = arr[arr > 0]
            row_band_rows.append({"row_band": band_index + 1, "row_start_inclusive": start,
                                  "row_end_exclusive": stop, "metric": name,
                                  "grid_cells": arr.size, "observed_cells": observed.size,
                                  "observed_percent": observed.size / arr.size * 100,
                                  "mean_count_all_cells": float(arr.mean()),
                                  "median_count_observed": float(np.median(observed)) if observed.size else np.nan,
                                  "p25_count_observed": float(np.percentile(observed, 25)) if observed.size else np.nan,
                                  "p75_count_observed": float(np.percentile(observed, 75)) if observed.size else np.nan})
    bands_path = output / "observation_count_native_row_bands.csv"
    write_csv(bands_path, row_band_rows)

    map_names = ("ascending", "descending", "both", "union")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for ax, name in zip(axes.flat, map_names):
        im = ax.imshow(counts[name], origin="upper", aspect="auto", cmap="viridis", vmin=0, vmax=len(files))
        ax.set_title(f"{name.replace('_', ' ').title()} valid days")
        ax.set_xlabel("Native FY grid column")
        ax.set_ylabel("Native FY grid row")
        fig.colorbar(im, ax=ax, label="Valid days")
    map_path = output / "observation_count_maps.png"
    fig.savefig(map_path, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for ax, name in zip(axes.flat, map_names):
        vals = counts[name]
        vals = vals[vals > 0]
        if vals.size:
            # Keep the x-axis centered on observed frequencies while retaining a
            # one-day margin so the first and last bars remain visible.
            step = max(1, len(files) // 60)
            upper = int(vals.max())
            bins = np.arange(0.5, upper + step + 1.5, step)
            ax.hist(vals, bins=bins, color="#287c8e", edgecolor="white", linewidth=0.3)
            ax.set_xlim(0, min(len(files), upper + step))
        ax.set_title(f"{name.replace('_', ' ').title()} (pixels observed at least once)")
        ax.set_xlabel("Valid days in 2016")
        ax.set_ylabel("Number of grid cells")
        ax.grid(axis="y", alpha=0.2)
    hist_path = output / "observation_count_histograms.png"
    fig.savefig(hist_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    thresholds = np.arange(1, len(files) + 1)
    for name in map_names:
        vals = counts[name].ravel()
        cumulative = np.array([np.count_nonzero(vals >= t) / vals.size for t in thresholds])
        ax.plot(thresholds, cumulative, label=name.replace("_", " "))
    ax.set(xlabel="Minimum valid days", ylabel="Fraction of all grid cells",
           title="2016 FY-3C observation frequency: threshold coverage", xlim=(1, len(files)), ylim=(0, 1))
    ax.grid(alpha=0.25)
    ax.legend()
    cdf_path = output / "observation_count_threshold_curve.png"
    fig.savefig(cdf_path, dpi=180)
    plt.close(fig)

    report_lines = [
        "# FY-3C 2016 升降轨像元观测频次统计", "",
        f"- 网格大小：{shape[0]} × {shape[1]}（{shape[0] * shape[1]:,} 个像元）。",
        f"- 实际读取日文件：{len(files)}/{len(dates)}；缺失日期：{', '.join(d.isoformat() for d in dates if d not in files) or '无'}。",
        "- 分母按实际存在的日文件计算；缺文件日期不当作无效观测日。有效像元按 HDF FillValue、valid_range 和已保存日掩膜共同核验。",
        "- `both` 是升、降轨同一天都有效的次数，`union` 是至少一轨有效的次数；两者不可互换。仅轨次数表示该日只有对应轨有效。",
        "- 观测频次直方图只对至少被相应指标观测一次的像元绘制，避免大量零值掩盖正频次分布；总体覆盖率见 CSV。",
        "- 当前正式 EASE-Grid 坐标尚未核定，空间图使用原始网格行列；分区表按原始行带汇总，不代表纬度带或行政/气候区域。", "",
        "## 全网格汇总", "", "| 指标 | 至少一次观测像元 | 占全部网格 | 正频次像元平均次数 | 正频次像元中位数 | P25–P75 | 最大次数 |", "|---|---:|---:|---:|---:|---:|---:|"
    ]
    for row in rows:
        report_lines.append(f"| {row['metric']} | {row['observed_cells']:,} | {row['observed_percent']:.2f}% | {row['mean_observed']:.2f} | {row['median_observed']:.0f} | {row['p25_observed']:.0f}–{row['p75_observed']:.0f} | {row['max']} |")
    report_lines += ["", "## 输出文件", "", "- `fy3c_2016_observation_counts.npz`：逐像元次数数组，键名为 `<metric>_count`。", "- `observation_count_summary.csv`：整体覆盖和次数分布摘要。", "- `observation_count_thresholds.csv`：达到指定阈值的像元数量及三种分母下的比例，分别为全部网格、至少一次被任一轨覆盖的像元、至少一次被本指标覆盖的像元。", "- `observation_count_native_row_bands.csv`：原始行带的分区统计，待正式坐标确认后可映射到纬度或其他地理区域。", "- `observation_count_maps.png`：升轨、降轨、共同及并集有效次数图。", "- `observation_count_histograms.png`：正频次像元的次数直方图，纵轴为像元数量而非概率密度。", "- `observation_count_threshold_curve.png`：阈值提高时覆盖像元比例的变化。", "", "次数分布用于判断低样本区域的成因，并为阈值敏感性分析提供依据；不能仅为减少空白而直接降低阈值。建议结合不同阈值下的像元保留率及相关系数稳定性共同选择阈值。", ""]
    report_path = output / "2016观测频次统计_结果说明.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return [npz_path, summary_path, threshold_path, bands_path, map_path, hist_path, cdf_path, report_path]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fy-dir", type=Path, default=PROJECT_ROOT / "data/FY3C_VSM_2016")
    parser.add_argument("--mask-file", type=Path, default=PROJECT_ROOT / "outputs/intermediate/fy3c_2016_valid_masks.npz")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "archive/03_早期数据探索/fy3c_observation_frequency_2016")
    args = parser.parse_args()

    dates = year_dates(2016)
    files = discover_files(args.fy_dir, dates)
    missing = [current.isoformat() for current in dates if current not in files]
    with h5py.File(next(iter(files.values())), "r") as hdf:
        shape = hdf["VSM_A"].shape
    if len(shape) != 2:
        raise ValueError(f"不是二维 FY 网格：{shape}")
    counts = {name: np.zeros(shape, dtype=np.uint16) for name in COUNT_FIELDS}
    print(f"2016 年文件：{len(files)}/{len(dates)}；缺失：{missing}", flush=True)
    with SavedMaskStream(args.mask_file, dates, shape) as masks:
        for index, current in enumerate(dates, 1):
            saved_a, saved_d = masks.next_day()
            if current not in files:
                if saved_a.any() or saved_d.any():
                    raise ValueError(f"{current} 文件缺失但掩膜非空")
            else:
                with h5py.File(files[current], "r") as hdf:
                    _, valid_a = decode_valid(hdf["VSM_A"])
                    _, valid_d = decode_valid(hdf["VSM_D"])
                if valid_a.shape != shape or valid_d.shape != shape:
                    raise ValueError(f"{current} 网格形状不一致")
                if not (np.array_equal(saved_a, valid_a) and np.array_equal(saved_d, valid_d)):
                    raise ValueError(f"{current} 已有掩膜与 HDF 有效性规则不一致")
                both = saved_a & saved_d
                counts["ascending"] += saved_a
                counts["descending"] += saved_d
                counts["both"] += both
                counts["union"] += saved_a | saved_d
                counts["ascending_only"] += saved_a & ~saved_d
                counts["descending_only"] += saved_d & ~saved_a
            if index % 30 == 0 or index == len(dates):
                print(f"已核验并累计 {index}/{len(dates)} 天", flush=True)

    paths = save_outputs(counts, args.output_dir, dates, files, shape)
    print("\n统计完成。全网格及至少一次有效观测像元数：", flush=True)
    for name in COUNT_FIELDS:
        array = counts[name]
        positive = array[array > 0]
        print(f"{name}: observed={positive.size:,}/{array.size:,} ({positive.size / array.size:.2%}), "
              f"median={np.median(positive) if positive.size else float('nan'):.1f}, max={array.max()}")
    print("输出文件：", flush=True)
    for path in paths:
        print(path.resolve(), flush=True)


if __name__ == "__main__":
    main()
