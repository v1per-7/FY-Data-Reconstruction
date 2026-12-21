"""Measure nearest same-day FY-3C observations on the native grid."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.ndimage import distance_transform_cdt

from analyze_fy3c_missing_morphology import decode


ROOT = Path(__file__).resolve().parents[2]
SHAPE = (586, 1383)
RADII = (2, 5, 10, 20)
BANDS = (-90, -60, -30, 0, 30, 60, 90)
SEED = 20261201


def annual_masks(source, year):
    files = {}
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() != ".hdf":
            continue
        match = re.search(r"_(\d{8})_", path.name)
        if match and match[1][:4] == str(year):
            day = date.fromisoformat(f"{match[1][:4]}-{match[1][4:6]}-{match[1][6:]}")
            if day in files:
                raise ValueError(f"Duplicate daily file for {day}")
            files[day] = path
    rng = np.random.default_rng(SEED)
    sampled = {}
    for month in range(1, 13):
        days = [day for day in files if day.month == month]
        if not days:
            raise ValueError(f"No daily files for {year}-{month:02d} under {source}")
        for index in sorted(rng.choice(len(days), min(2, len(days)), replace=False)):
            sampled[days[index]] = None
    domain = np.zeros(SHAPE, dtype=bool)
    for day, path in sorted(files.items()):
        with h5py.File(path) as hdf:
            a, d = hdf["VSM_A"], hdf["VSM_D"]
            if a.shape != SHAPE or d.shape != SHAPE:
                raise ValueError(f"Unexpected grid in {path}")
            valid = decode(a) | decode(d)
        domain |= valid
        if day in sampled:
            sampled[day] = valid
    start = date(year, 1, 1)
    calendar = [start + timedelta(days=i) for i in range((date(year + 1, 1, 1) - start).days)]
    absent = [day for day in calendar if day not in files]
    return domain, sampled, absent, len(files)


def gap_counts(domain, sampled):
    # Spherical cylindrical equal-area inverse for the documented native grid.
    y = ((SHAPE[0] - 1) / 2 - np.arange(SHAPE[0])) * 25067.525
    lat = np.degrees(np.arcsin(y * np.cos(np.deg2rad(30)) / 6371228))
    groups = [np.ones(SHAPE[0], dtype=bool)]
    groups.extend((lat >= south) & (lat < north) for south, north in zip(BANDS, BANDS[1:]))
    totals = np.zeros((len(groups), 1 + len(RADII)), dtype=np.int64)
    for valid in sampled.values():
        missing = domain & ~valid
        # The transform has no finite distances if the input day has no observations.
        distance = (distance_transform_cdt(~valid, metric="chessboard")
                    if valid.any() else np.full(SHAPE, np.inf))
        for i, rows in enumerate(groups):
            selected = distance[rows][missing[rows]]
            totals[i, 0] += selected.size
            totals[i, 1:] += [np.count_nonzero(selected <= radius) for radius in RADII]
    np.testing.assert_array_equal(totals[0], totals[1:].sum(axis=0))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2018)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Markdown report path")
    args = parser.parse_args()
    source = args.source or ROOT / "data" / f"FY3C_VSM_{args.year}"
    domain, sampled, absent, file_count = annual_masks(source, args.year)
    totals = gap_counts(domain, sampled)
    bands = ["全域"] + [f"{south}° 至 {north}°" for south, north in zip(BANDS, BANDS[1:])]
    lines = [
        f"# A0｜{args.year} 年自然缺口到同日观测的距离",
        "",
        f"数据目录为 `{source.resolve()}`。读取 {file_count} 个日文件。任一轨在原始有效范围内且"
        f"非填充值即视为当日有效。全年至少一次有效的 **{domain.sum():,} 个像元**构成 FY 可观测域。",
        f"原始文件缺失日期（不参与日抽样）为 {', '.join(map(str, absent)) or '无'}。",
        "",
        f"每月从有文件的日期中随机抽取至多两天（种子 {SEED}），共 {len(sampled)} 天。"
        "在可观测域内，以这些日期中两轨均无有效值的像元日为分母。"
        "距离按到最近同日有效像元的行列最大差计算，单位为原生网格格数。"
        "采用原生数组边界，经度两端不连接。纬度带由 FY 原生 EASE-Grid 球面等积参数反算。",
        "",
        "| 纬度带 | 自然缺口像元日 | ≤2 格（5×5） | ≤5 格（11×11） | ≤10 格（21×21） | ≤20 格（41×41） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for band, (count, *hits) in zip(bands, totals):
        fractions = [f"{hit / count:.2%}" if count else "—" for hit in hits]
        lines.append(f"| {band} | {count:,} | " + " | ".join(fractions) + " |")
    lines += [
        "",
        "全域占比按缺口像元日汇总。每一列是累积占比。"
        "该结果用于衡量同日观测能否被指定窗口覆盖，观测对填补精度的贡献需要通过评分试验验证。",
        "",
        f"抽样日期为 {', '.join(map(str, sorted(sampled)))}。",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines) + "\n"
    args.output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
