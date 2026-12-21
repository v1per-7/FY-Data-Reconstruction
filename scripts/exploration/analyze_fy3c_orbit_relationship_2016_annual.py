# -*- coding: utf-8 -*-
"""2016 FY-3C pixel-wise A/D temporal agreement, with streamed mask validation.

Uses every same-day paired valid observation; thresholds select pixels, not days.
Writes Pearson/count/Bias/RMSE/sensitivity figures, full metric arrays and reports.
No CSV or Spearman output. Missing daily files are reported and never interpolated.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import date, timedelta
import json
from pathlib import Path
import re
import sys
import zipfile

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = (2, 5, 10, 20, 30)
MAIN_THRESHOLD = 30
DISPLAY_MIN_PAIRS = 5
DATE_PATTERN = re.compile(r"_(\d{8})_")
UNITS = "cm3/cm3"


def discover_files(directory: Path, dates: list[date]) -> dict[date, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"FY 数据目录不存在：{directory}")
    expected = set(dates)
    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".hdf":
            continue
        match = DATE_PATTERN.search(path.name)
        if not match:
            continue
        current = date.fromisoformat(
            f"{match[1][:4]}-{match[1][4:6]}-{match[1][6:]}"
        )
        if current not in expected:
            continue
        if current in files:
            raise ValueError(f"{current} 存在重复文件：{files[current]} / {path}")
        files[current] = path
    if not files:
        raise FileNotFoundError("未找到 2016 年 FY 日文件")
    return files


def decode_dataset(dataset: h5py.Dataset) -> tuple[np.ndarray, np.ndarray]:
    raw = dataset[:]
    attrs = dataset.attrs
    # Require calibration/validity metadata rather than silently assuming units.
    for name in ("FillValue", "valid_range", "Slope", "Intercept"):
        if name not in attrs:
            raise ValueError(f"{dataset.name} 缺少属性 {name}")
    fill = np.asarray(attrs["FillValue"]).reshape(-1)[0]
    lower, upper = np.asarray(attrs["valid_range"]).reshape(-1)
    slope = float(np.asarray(attrs["Slope"]).reshape(-1)[0])
    intercept = float(np.asarray(attrs["Intercept"]).reshape(-1)[0])
    unit = attrs.get("units", b"")
    unit = unit.decode().strip() if isinstance(unit, bytes) else str(unit).strip()
    if unit != UNITS or not np.isfinite([slope, intercept]).all():
        raise ValueError(f"{dataset.name} 单位或定标参数异常：{unit}")
    values = raw.astype(np.float64) * slope + intercept
    valid = (raw != fill) & (raw >= lower) & (raw <= upper)
    valid &= np.isfinite(values)
    return values, valid


class SavedMaskStream:
    """Read one day at a time from NPZ's C-order Boolean NPY members.

    np.load(mask_a) would decompress the whole 366-day array into RAM.
    Here both masks are read sequentially, retaining only the current day.
    """

    def __init__(self, path: Path, dates: list[date], shape: tuple[int, int]):
        self.path, self.dates, self.shape = path, dates, shape
        self.stack = ExitStack()

    def __enter__(self):
        try:
            archive = self.stack.enter_context(zipfile.ZipFile(self.path))
            with archive.open("dates.npy") as handle:
                dates = np.lib.format.read_array(handle, allow_pickle=False)
            if dates.tolist() != [current.isoformat() for current in self.dates]:
                raise ValueError("已保存掩膜的日期必须完整对应 2016 年 366 天")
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


class PairedAccumulator:
    """Float64 online centered moments; count fits all 366 days in uint16."""

    def __init__(self, shape: tuple[int, int]):
        self.count = np.zeros(shape, dtype=np.uint16)
        self.mean_a = np.zeros(shape, dtype=np.float64)
        self.mean_d = np.zeros(shape, dtype=np.float64)
        self.m2_a = np.zeros(shape, dtype=np.float64)
        self.m2_d = np.zeros(shape, dtype=np.float64)
        self.covariance = np.zeros(shape, dtype=np.float64)
        self.squared_difference = np.zeros(shape, dtype=np.float64)

    def update(self, a: np.ndarray, d: np.ndarray, paired: np.ndarray) -> None:
        paired = paired & np.isfinite(a) & np.isfinite(d)
        self.count[paired] += 1
        n = self.count[paired].astype(np.float64)
        x, y = a[paired], d[paired]
        delta_a, delta_d = x - self.mean_a[paired], y - self.mean_d[paired]
        new_a = self.mean_a[paired] + delta_a / n
        new_d = self.mean_d[paired] + delta_d / n
        self.m2_a[paired] += delta_a * (x - new_a)
        self.m2_d[paired] += delta_d * (y - new_d)
        self.covariance[paired] += delta_a * (y - new_d)
        self.squared_difference[paired] += (x - y) ** 2
        self.mean_a[paired], self.mean_d[paired] = new_a, new_d

    def finish(self) -> dict[str, np.ndarray]:
        has_pairs = self.count > 0
        correlation_valid = (self.count >= 2) & (self.m2_a > 0) & (self.m2_d > 0)
        denominator = np.sqrt(np.maximum(self.m2_a, 0) * np.maximum(self.m2_d, 0))
        pearson = np.full(self.count.shape, np.nan, dtype=np.float64)
        np.divide(self.covariance, denominator, out=pearson, where=correlation_valid)
        pearson[correlation_valid] = np.clip(pearson[correlation_valid], -1, 1)
        bias = np.where(has_pairs, self.mean_a - self.mean_d, np.nan)
        mse = np.full(self.count.shape, np.nan, dtype=np.float64)
        np.divide(self.squared_difference, self.count, out=mse, where=has_pairs)
        return {"paired_days": self.count.copy(), "pearson": pearson,
                "bias": bias, "rmse": np.sqrt(mse)}


def distribution(values: np.ndarray) -> dict[str, float | int]:
    valid = values[np.isfinite(values)]
    if not valid.size:
        return {"n": 0, "mean": np.nan, "q25": np.nan,
                "median": np.nan, "q75": np.nan}
    q25, median, q75 = np.percentile(valid, [25, 50, 75])
    return {"n": int(valid.size), "mean": float(valid.mean()),
            "q25": float(q25), "median": float(median), "q75": float(q75)}


def summary_rows(result: dict[str, np.ndarray], thresholds=THRESHOLDS) -> list[dict]:
    count = result["paired_days"]
    observed = int(np.count_nonzero(count))
    rows = []
    for threshold in thresholds:
        eligible = count >= threshold
        n = int(eligible.sum())
        pearson = distribution(result["pearson"][eligible])
        rows.append({"threshold": threshold, "eligible": n,
                     "grid_percent": n / count.size * 100,
                     "observed_percent": n / observed * 100 if observed else np.nan,
                     "undefined": n - pearson["n"], "pearson": pearson,
                     "bias": distribution(result["bias"][eligible]),
                     "rmse": distribution(result["rmse"][eligible])})
    return rows


def save_map(field, title, label, cmap, limits, path):
    fig, ax = plt.subplots(figsize=(15, 6), constrained_layout=True)
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad("#e8e8e8")
    # Native row/column display; no provisional EPSG or latitude is assigned.
    image = ax.imshow(field, origin="upper", aspect="auto", interpolation="nearest", cmap=palette,
                      vmin=limits[0], vmax=limits[1])
    ax.set_title(title)
    ax.set_xlabel("Native FY grid column")
    ax.set_ylabel("Native FY grid row (original array order)")
    fig.colorbar(image, ax=ax, label=label, shrink=0.85)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_figures(result, rows, output, available_days, main_threshold=MAIN_THRESHOLD):
    count = result["paired_days"]
    eligible = count >= main_threshold
    paths = [save_map(
        count, f"FY-3C 2016: same-day A/D paired valid days ({available_days}/366 files)",
        "Paired valid days", "viridis", (0, 366),
        output / "annual_common_valid_days.png")]
    paths.append(save_map(
        np.where(eligible, result["pearson"], np.nan),
        f"FY-3C 2016: pixel-wise A/D Pearson correlation (paired days >= {main_threshold})",
        "Pearson r; grey = insufficient pairs or undefined correlation",
        "RdBu_r", (-1, 1), output / "annual_pearson.png"))
    fig, axes = plt.subplots(2, 1, figsize=(15, 11), constrained_layout=True)
    for ax, key, cmap, limits, label in zip(
        axes, ("bias", "rmse"), ("RdBu_r", "magma"),
        ((-0.05, 0.05), (0, 0.10)), ("Bias A-D (cm3/cm3)", "RMSE A-D (cm3/cm3)")
    ):
        palette = plt.get_cmap(cmap).copy()
        palette.set_bad("#e8e8e8")
        image = ax.imshow(np.where(eligible, result[key], np.nan), origin="upper",
                          aspect="auto", cmap=palette, vmin=limits[0], vmax=limits[1])
        ax.set_title(f"FY-3C 2016: {label} (paired days >= {main_threshold})")
        ax.set_xlabel("Native FY grid column")
        ax.set_ylabel("Native FY grid row (original array order)")
        fig.colorbar(image, ax=ax, label=label, extend="both" if key == "bias" else "max")
    path = output / "annual_bias_rmse.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    x = np.arange(len(rows))
    axes[0, 0].bar(x - 0.18, [r["eligible"] for r in rows], 0.36, label="Threshold eligible")
    axes[0, 0].bar(x + 0.18, [r["pearson"]["n"] for r in rows], 0.36, label="Pearson defined")
    axes[0, 0].set_xticks(x, [f">= {r['threshold']} days" for r in rows])
    axes[0, 0].set_ylabel("Number of grid cells")
    axes[0, 0].set_title("Pixel selection by threshold")
    axes[0, 0].legend()
    for row in rows:
        values = result["pearson"][count >= row["threshold"]]
        values = np.sort(values[np.isfinite(values)])
        if values.size:
            axes[0, 1].plot(values, np.arange(1, values.size + 1) / values.size,
                            label=f">= {row['threshold']} days (n={values.size:,})")
    axes[0, 1].set(xlim=(-1, 1), ylim=(0, 1), xlabel="Pearson r",
                   ylabel="Cumulative fraction of pixels", title="Pearson empirical CDF")
    axes[0, 1].legend()
    axes[1, 0].hist(count[count > 0], bins=np.r_[np.arange(0.5, 366.5, 5), 366.5], color="#238b45")
    axes[1, 0].set(xlabel="Paired valid days", ylabel="Number of grid cells",
                   title="Sample-size distribution (only cells with >=1 paired day)")
    for row in rows:
        threshold = row['threshold']
        axes[1, 0].axvline(threshold, linestyle="--", label=str(threshold))
    axes[1, 0].legend(title="Threshold")
    bounds = [row['threshold'] for row in rows] + [367]
    for lower, upper in zip(bounds[:-1], bounds[1:]):
        label = f"{lower}-{upper-1} days" if upper < 367 else f">={lower} days"
        values = result["pearson"][(count >= lower) & (count < upper)]
        values = np.sort(values[np.isfinite(values)])
        if values.size:
            axes[1, 1].plot(values, np.arange(1, values.size + 1) / values.size,
                            label=f"{label} (n={values.size:,})")
    axes[1, 1].set(xlim=(-1, 1), ylim=(0, 1), xlabel="Pearson r",
                   ylabel="Cumulative fraction of pixels", title="Disjoint sample-size groups")
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle("FY-3C 2016: threshold sensitivity (all paired dates used per pixel)")
    path = output / "annual_threshold_sensitivity.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)
    return paths


def support_classes(result, main_threshold=MAIN_THRESHOLD, display_min_pairs=DISPLAY_MIN_PAIRS):
    """Disjoint provenance/sample classes, not statistical confidence classes."""
    count, r = result['paired_days'], result['pearson']
    finite = np.isfinite(r)
    status = np.zeros(count.shape, dtype=np.uint8)
    status[(count == 0) & (result['union_days'] > 0)] = 1
    status[count == 1] = 2
    status[(count >= 2) & ~finite] = 3
    status[finite & (count < display_min_pairs)] = 4
    status[finite & (count >= display_min_pairs) & (count < main_threshold)] = 5
    status[finite & (count >= main_threshold)] = 6
    labels = [
        '两轨全年均无有效观测（不是陆地分类）',
        '存在单轨观测，但全年无同日配对',
        '仅1对观测，无法计算Pearson',
        '至少2对但至少一轨序列恒定，Pearson未定义',
        f'Pearson可计算但低于展示门槛{display_min_pairs}天',
        f'展示门槛内的低样本像元（{display_min_pairs}≤n<{main_threshold}）',
        f'达到主门槛且Pearson可计算（n≥{main_threshold}）',
    ]
    return status, labels


def save_flexible_figures(result, output, main_threshold, display_min_pairs):
    count, r = result['paired_days'], result['pearson']
    status, labels = support_classes(result, main_threshold, display_min_pairs)
    paths = [save_map(
        np.where(count >= display_min_pairs, r, np.nan),
        f'FY-3C 2016: A/D Pearson, expanded display (n >= {display_min_pairs})',
        f'Pearson r; interpret with sample support; main threshold = {main_threshold}',
        'RdBu_r', (-1, 1), output / 'annual_pearson_flexible.png')]
    paths.append(save_map(
        r, 'FY-3C 2016: all mathematically defined A/D Pearson (n >= 2; diagnostic only)',
        'Pearson r; n=2 always gives +/-1 for nonconstant pairs; grey = undefined',
        'RdBu_r', (-1, 1), output / 'annual_pearson_all_computable.png'))

    colors = ['#eeeeee', '#777777', '#9d7ac1', '#ed9d32', '#c9b4df', '#66c2a5', '#2471a3']
    english_labels = [
        'No valid A or D observation all year (not a land mask)',
        'Single-orbit observations exist, but no same-day A/D pairs',
        'Only 1 pair: Pearson undefined',
        'n >= 2, but a constant series: Pearson undefined',
        f'Pearson defined, but n < display minimum ({display_min_pairs})',
        f'Pearson defined, {display_min_pairs} <= n < {main_threshold}: low sample support',
        f'Pearson defined, n >= {main_threshold}: main sample threshold',
    ]
    fig, ax = plt.subplots(figsize=(15, 8), constrained_layout=True)
    ax.imshow(status, origin='upper', aspect='auto', interpolation='nearest',
              cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(-0.5, 7.5), 7))
    ax.set(title='FY-3C 2016: why a pixel is displayed or omitted (sample/provenance classes)',
           xlabel='Native FY grid column', ylabel='Native FY grid row')
    ax.legend(handles=[Patch(facecolor=color, label=f'{label} (pixels: {np.count_nonzero(status == i):,})')
                       for i, (color, label) in enumerate(zip(colors, english_labels))],
              loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=9)
    path = output / 'annual_pearson_sample_support.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    comparison_thresholds = sorted({2, display_min_pairs, 10, main_threshold}, reverse=True)
    fig, axes = plt.subplots(len(comparison_thresholds), 1,
                             figsize=(15, 4 * len(comparison_thresholds)), constrained_layout=True)
    palette = plt.get_cmap('RdBu_r').copy()
    palette.set_bad('#e8e8e8')
    for ax, threshold in zip(np.atleast_1d(axes), comparison_thresholds):
        selected = (count >= threshold) & np.isfinite(r)
        im = ax.imshow(np.where(selected, r, np.nan), origin='upper', aspect='auto',
                       interpolation='nearest', cmap=palette, vmin=-1, vmax=1)
        ax.set(title=f'Paired days >= {threshold}: {selected.sum():,} pixels with defined Pearson',
               xlabel='Native FY grid column', ylabel='Native FY grid row')
    fig.colorbar(im, ax=np.atleast_1d(axes).tolist(), label='Pearson r (identical colour scale)', shrink=0.8)
    fig.suptitle('Same annual Pearson per pixel: thresholds change pixel selection only; n=2 is diagnostic')
    path = output / 'annual_pearson_threshold_comparison.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths, status, labels


def build_report(result, rows, dates, files, source, masks,
                 main_threshold=MAIN_THRESHOLD, display_min_pairs=DISPLAY_MIN_PAIRS):
    count = result["paired_days"]
    missing = [current.isoformat() for current in dates if current not in files]
    observed = int(np.count_nonzero(count))
    samples = distribution(count[count > 0])
    main = next(row for row in rows if row["threshold"] == main_threshold)
    main_r = result["pearson"][count >= main_threshold]
    main_r = main_r[np.isfinite(main_r)]
    lines = [
        "# 2016 年 FY-3C 固定像元升降轨全年时间一致性分析", "",
        "## 数据与计算定义", "",
        f"- 日期范围：{dates[0]} 至 {dates[-1]}，应有 {len(dates)} 天，实际读取 {len(files)} 个日文件。",
        f"- 缺失日期：{'、'.join(missing) if missing else '无'}；缺失日不补值，不贡献配对样本。",
        f"- 输入数据目录：`{source}`。",
        f"- 已有掩膜：`{masks}`；逐日与 HDF 有效性规则核对，包括缺失日空掩膜检查。",
        "- 有效性规则：原始值不是 FillValue、处于 valid_range 内，定标后为有限值；使用 HDF 的 Slope 和 Intercept 转换为 cm3/cm3。",
        f"- 原始网格：{count.shape[0]} × {count.shape[1]}，共 {count.size:,} 个网格像元。",
        "- 对同一像元，使用全年所有同日升轨与降轨均有效的 VSM 对；不同像元的参与日期可以不同且不连续。",
        "- Pearson：该固定像元升轨时间序列与同日期降轨时间序列的线性相关；任一序列恒定时不定义相关系数。",
        "- Bias：配对日期内 mean(A-D)，正值表示升轨较湿，负值表示降轨较湿。",
        "- RMSE：sqrt(mean((A-D)^2))，衡量两轨之间差异，不能解释为相对真实土壤湿度的误差。",
        f"- 主结果筛选共同有效天数 ≥{main_threshold} 的像元；扩展展示门槛为 ≥{display_min_pairs} 天；不同门槛均使用同一像元全部配对日期。",
        "- 累计使用逐日 float64 在线中心矩，避免全年数组占用大量内存；共同天数使用 uint16，避免超过 255 天溢出。", "",
        "## 样本量与阈值对比", "",
        f"全年至少有一次配对观测的像元：{observed:,}/{count.size:,}（{observed / count.size:.2%}，分母为全部网格，包含海洋等无观测区域）。",
        f"这部分像元的共同天数：最大 {int(count.max())} 天，中位数 {samples['median']:.1f} 天，四分位范围 [{samples['q25']:.1f}, {samples['q75']:.1f}] 天。", "",
        "| 门槛 | 达标像元 | 占全部网格 | 占至少一次配对像元 | Pearson 可计算像元 | Pearson 中位数 | Pearson 四分位范围 | Bias 中位数 | RMSE 中位数 |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in rows:
        r = row["pearson"]
        lines.append(f"| ≥{row['threshold']} 天 | {row['eligible']:,} | {row['grid_percent']:.2f}% | {row['observed_percent']:.2f}% | {r['n']:,} | {r['median']:.4f} | [{r['q25']:.4f}, {r['q75']:.4f}] | {row['bias']['median']:.4f} | {row['rmse']['median']:.4f} |")
    lines += ["", "Bias 和 RMSE 单位均为 cm3/cm3。统计对每个像元等权，均值/中位数不是把全部像元日期混合后计算的指标。", "",
              "## 主结果统计与解读", ""]
    for key, label in (("pearson", "Pearson"), ("bias", "Bias(A-D)"), ("rmse", "RMSE")):
        stats = main[key]
        lines.append(f"- {label}：可计算像元 {stats['n']:,}，均值 {stats['mean']:.4f}，中位数 {stats['median']:.4f}，四分位范围 [{stats['q25']:.4f}, {stats['q75']:.4f}]。")
    lines.append(f"- 共同天数达标但 Pearson 无法计算的像元：{main['undefined']:,}。")
    if main_r.size:
        lines += [f"- Pearson ≥0.8 的像元占 {np.mean(main_r >= 0.8):.2%}，Pearson <0 的像元占 {np.mean(main_r < 0):.2%}；分母均为主门槛下 Pearson 可计算像元。", "",
                  f"在共同有效天数 ≥{main_threshold} 的像元中，全年升降轨 Pearson 中位数为 {main['pearson']['median']:.3f}，两轨全年变化的线性一致性可据此评价。Bias 中位数为 {main['bias']['median']:.4f}、RMSE 中位数为 {main['rmse']['median']:.4f} cm3/cm3；相关性较高并不意味着两轨数值完全相同。"]
    medians = "、".join(f"{row['pearson']['median']:.3f}" for row in rows)
    threshold_text = '、'.join(f"≥{row['threshold']}" for row in rows)
    lines += ["", f"{threshold_text} 天的 Pearson 中位数依次为 {medians}。主门槛保留了全年至少一次配对像元的 {main['observed_percent']:.2f}%；应结合像元保留率与系数分布判断门槛是否合适，不能只追求更高的相关系数。", "",
              "阈值比较反映样本筛选对空间覆盖范围和指标分布的影响。同一像元不会因门槛改变而改变计算日期及相关系数；不同门槛的汇总差异来自纳入的像元集合变化。敏感性图同时提供相邻门槛之间的互斥样本量分组。", "",
              "## 图像说明", "",
              "| 文件 | 含义 |", "|---|---|",
              "| [annual_common_valid_days.png](annual_common_valid_days.png) | 全部网格的同日共同有效天数，色标 0–366；0 表示没有配对，不能据此判断土地类型。 |",
              f"| [annual_pearson.png](annual_pearson.png) | ≥{main_threshold} 天像元的全年时间相关；灰色表示样本不足或相关系数不定义。 |",
              f"| [annual_bias_rmse.png](annual_bias_rmse.png) | ≥{main_threshold} 天像元的两轨偏差和均方根差异；灰色表示样本不足。Bias 色标 ±0.05、RMSE 色标 0–0.10 cm3/cm3，超出范围的值用端点颜色表示（色标三角标记），数值统计保留真实值。 |",
              "| [annual_threshold_sensitivity.png](annual_threshold_sensitivity.png) | 门槛像元数量、Pearson 累积分布、共同天数分布及互斥样本量分组对比；累积分布纵轴是像元累计比例。 |", "",
              "图像使用原始 FY 数组行列号（第 0 行在上），未赋予临时 EPSG:6933 坐标。地图方向与正式地理配准需要官方网格定义核验；这种行列展示不影响同一像元的数值配对。", "",
              "## 汇报时的边界", "",
              "- 全年原始序列相关性同时包含季节变化和短期变化，不能直接证明日尺度降雨响应一致；季节及去季节分析留待后续。",
              f"- {main_threshold} 天是初步样本门槛，不是显著性或置信度保证；相邻日期可能存在时间自相关。",
              "- 共同日期可能集中在特定月份，因此全年窗口不意味着每个像元全年各月都有样本。",
              "- 未使用独立陆地掩膜，像元占比不是陆地覆盖率，也不是全球土壤湿度产品的有效比例。",
              "- 配对观测有选择性，结论只适用于参与分析的像元和日期，不能直接外推到始终无观测区域。",
              "- 先前季度结果使用 ≥5 天门槛；季度和全年结果不能直接解释为扩大窗口的单一效果，还包含样本筛选变化。", "",
              "## 重新运行", "", "```powershell",
              "python -u scripts/exploration/analyze_fy3c_orbit_relationship_2016_annual.py", "```", ""]
    status, labels = support_classes(result, main_threshold, display_min_pairs)
    shown = (count >= display_min_pairs) & np.isfinite(result['pearson'])
    original = (count >= main_threshold) & np.isfinite(result['pearson'])
    gain = shown & ~original
    lines += [
        '## 扩展展示与空白原因', '',
        f'- 主门槛≥{main_threshold}天：Pearson可展示 {original.sum():,} 个像元。',
        f'- 扩展门槛≥{display_min_pairs}天：Pearson可展示 {shown.sum():,} 个像元，新增 {gain.sum():,} 个。',
        f'- 数学上可计算的全部Pearson：{np.isfinite(result["pearson"]).sum():,} 个像元；这是≥2对且两轨均非恒定的集合。',
        '- 这些阈值是样本量标签，不是统计置信等级，也不按相关系数大小或地理位置选择阈值。',
        '- 不足展示门槛、没有同日配对、序列恒定是不同原因，必须结合样本分类图读图。无配对处降低阈值也不能产生相关系数。',
        '- 只有2对观测且两轨非恒定时，Pearson必为±1；≥2天图仅用于诊断，不能作为强一致性证据。≥5天的新增像元同样应视为探索结果。',
        '- 没有同日配对或恒定序列不能用0替代；0表示实际可计算且无线性相关。未做空间插值或借用Union观测替代配对。',
        '- 赤道附近灰区不能直接断定都是不足30天；需要检查下表及分类图中的全年无观测、无配对和恒定序列。行列图尚未正式地理配准。', '',
        '| 样本/观测类别 | 像元数 |', '|---|---:|',
    ]
    lines += [f'| {label} | {np.count_nonzero(status == i):,} |' for i, label in enumerate(labels)]
    lines += [
        '', '| 新增文件 | 含义 |', '|---|---|',
        f'| [annual_pearson_flexible.png](annual_pearson_flexible.png) | ≥{display_min_pairs}天的扩展展示，色标仍为−1至1；须与样本分类图一起解读。 |',
        '| [annual_pearson_all_computable.png](annual_pearson_all_computable.png) | 所有数学上可计算的像元；含2对观测的诊断结果。 |',
        '| [annual_pearson_sample_support.png](annual_pearson_sample_support.png) | 逐像元观测/样本类别，区分各种空白原因及低样本像元。 |',
        '| [annual_pearson_threshold_comparison.png](annual_pearson_threshold_comparison.png) | 相同色标的不同展示门槛对照。 |',
        '| annual_metrics.npz | 全部未按门槛裁剪的paired_days、union_days、pearson、bias、rmse及support_class；日期包含全年366天，file_available标明实际文件。 |',
        '| annual_metrics_metadata.json | 阈值、分类代码、指标定义与数据来源。 |', '',
        '自定义示例：', '', '```powershell',
        'python -u scripts/exploration/analyze_fy3c_orbit_relationship_2016_annual.py --main-threshold 30 --display-min-pairs 5 --thresholds 2 5 10 20 30',
        '```', '',
        '建议用主门槛结果报告总体结论，用扩展图检查低样本区域。需要全覆盖时应另外定义基于模型/插值的估计产品并验证；不能称为2016年实测逐像元相关性。', '',
    ]
    return "\n".join(lines)


def paired_day_threshold(value):
    number = int(value)
    if not 2 <= number <= 366:
        raise argparse.ArgumentTypeError('配对天数门槛必须介于2和366之间')
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fy-dir', type=Path, default=PROJECT_ROOT / 'data/FY3C_VSM_2016')
    parser.add_argument('--mask-file', type=Path, default=PROJECT_ROOT / 'outputs/intermediate/fy3c_2016_valid_masks.npz')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_ROOT / 'archive/03_早期数据探索/fy3c_orbit_relationship_2016_annual')
    parser.add_argument('--main-threshold', type=paired_day_threshold, default=MAIN_THRESHOLD,
                        help='主统计/主图最少配对天数（默认30）')
    parser.add_argument('--display-min-pairs', type=paired_day_threshold, default=DISPLAY_MIN_PAIRS,
                        help='探索性扩展图最少配对天数（默认5，不能大于主门槛）')
    parser.add_argument('--thresholds', nargs='+', type=paired_day_threshold, default=THRESHOLDS,
                        help='敏感性对照门槛（自动加入主门槛及扩展门槛）')
    args = parser.parse_args(argv)
    if args.display_min_pairs > args.main_threshold:
        parser.error('--display-min-pairs 不能大于 --main-threshold')
    args.thresholds = sorted(set(args.thresholds) | {args.main_threshold, args.display_min_pairs})
    return args


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    dates = [date(2016, 1, 1) + timedelta(days=i) for i in range(366)]
    files = discover_files(args.fy_dir, dates)
    missing = [str(current) for current in dates if current not in files]
    print(f"2016 年文件检查：{len(files)}/366，缺失日期：{missing}", flush=True)
    with h5py.File(files[min(files)], "r") as hdf:
        shape = hdf["VSM_A"].shape
    if len(shape) != 2:
        raise ValueError(f"不是二维 FY 网格：{shape}")
    accumulator = PairedAccumulator(shape)
    union_days = np.zeros(shape, dtype=np.uint16)
    with SavedMaskStream(args.mask_file, dates, shape) as masks:
        for index, current in enumerate(dates, 1):
            saved_a, saved_d = masks.next_day()
            if current not in files:
                if saved_a.any() or saved_d.any():
                    raise ValueError(f"{current} 原始文件缺失但已有掩膜非空")
            else:
                with h5py.File(files[current], "r") as hdf:
                    a, valid_a = decode_dataset(hdf["VSM_A"])
                    d, valid_d = decode_dataset(hdf["VSM_D"])
                if a.shape != shape or d.shape != shape:
                    raise ValueError(f"{current} 网格形状不一致")
                if not (np.array_equal(saved_a, valid_a) and np.array_equal(saved_d, valid_d)):
                    raise ValueError(f"{current} 已有掩膜与 HDF 有效性规则不一致")
                accumulator.update(a, d, saved_a & saved_d)
                union_days += saved_a | saved_d
            if index % 30 == 0 or index == len(dates):
                print(f"读取/掩膜核验/累计：{index}/366（{current}）", flush=True)
    result = accumulator.finish()
    result['union_days'] = union_days
    del accumulator
    rows = summary_rows(result, args.thresholds)
    print("全年累计完成；生成结果图和报告。", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = save_figures(result, rows, args.output_dir, len(files), args.main_threshold)
    extra_paths, status, labels = save_flexible_figures(
        result, args.output_dir, args.main_threshold, args.display_min_pairs)
    paths.extend(extra_paths)
    metrics_path = args.output_dir / 'annual_metrics.npz'
    np.savez_compressed(metrics_path, **result, support_class=status,
                        dates=np.array([str(current) for current in dates]),
                        file_available=np.array([current in files for current in dates]))
    metadata_path = args.output_dir / 'annual_metrics_metadata.json'
    metadata = {
        'main_threshold': args.main_threshold, 'display_min_pairs': args.display_min_pairs,
        'sensitivity_thresholds': args.thresholds,
        'sample_classes': {str(i): {'label': label, 'pixels': int(np.count_nonzero(status == i))}
                           for i, label in enumerate(labels)},
        'source_directory': str(args.fy_dir.resolve()), 'mask_file': str(args.mask_file.resolve()),
        'available_files': len(files), 'missing_dates': missing,
        'grid_definition': 'Native FY array rows/columns; no geographic reprojection',
        'metrics': {'pearson': 'All same-day paired dates; NaN for n<2 or a constant series',
                    'bias': 'mean(A-D), cm3/cm3', 'rmse': 'sqrt(mean((A-D)^2)), cm3/cm3',
                    'paired_days': 'Number of same-day valid A/D pairs',
                    'union_days': 'Number of dates with at least one valid orbit'},
        'note': 'Thresholds select pixels only. No imputation. n=2 Pearson is diagnostic only.',
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    paths.extend([metrics_path, metadata_path])
    report = build_report(result, rows, dates, files, args.fy_dir, args.mask_file,
                          args.main_threshold, args.display_min_pairs)
    report_path = args.output_dir / "2016全年两轨时间一致性_结果解读.md"
    report_path.write_text(report, encoding="utf-8")
    count = result["paired_days"]
    print(f"\n全年网格 {count.size:,} 个；至少一次配对 {np.count_nonzero(count):,} 个；共同天数最大 {count.max()}。")
    for row in rows:
        print(f">={row['threshold']} 天：达标像元 {row['eligible']:,}，占全部网格 {row['grid_percent']:.2f}%，"
              f"Pearson 可计算 {row['pearson']['n']:,}，中位数 {row['pearson']['median']:.4f}，"
              f"Bias 中位数 {row['bias']['median']:.4f}，RMSE 中位数 {row['rmse']['median']:.4f}。")
    main_row = next(row for row in rows if row["threshold"] == args.main_threshold)
    for key in ("pearson", "bias", "rmse"):
        stats = main_row[key]
        print(f"主门槛 {key}：均值 {stats['mean']:.4f}，中位数 {stats['median']:.4f}，"
              f"四分位范围 [{stats['q25']:.4f}, {stats['q75']:.4f}]")
    print(f"主门槛内恒定序列导致 Pearson 未定义：{main_row['undefined']:,} 个像元。")
    print("输出文件：", flush=True)
    for path in [*paths, report_path]:
        print(path.resolve(), flush=True)


if __name__ == "__main__":
    main()
