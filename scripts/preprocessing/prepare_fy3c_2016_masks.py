# -*- coding: utf-8 -*-
"""整理 FY-3C 2015--2019 缺失日期并生成 2016 日有效掩膜。"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FY_ROOT = Path(r"D:\风云数据\FY-3C_VSM")
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "intermediate"
MISSING_CSV = OUTPUT_DIR / "fy3c_missing_dates_2015_2019.csv"
SUMMARY_CSV = OUTPUT_DIR / "fy3c_date_coverage_summary_2015_2019.csv"
MASK_NPZ = OUTPUT_DIR / "fy3c_2016_valid_masks.npz"
MASK_CSV = OUTPUT_DIR / "fy3c_2016_daily_mask_summary.csv"
DATE_PATTERN = re.compile(r"_(\d{8})_")


def all_dates(year: int) -> list[date]:
    start = date(year, 1, 1)
    return [start + timedelta(days=i) for i in range((date(year + 1, 1, 1) - start).days)]


def discover() -> dict[date, list[Path]]:
    by_date: dict[date, list[Path]] = defaultdict(list)
    for path in FY_ROOT.rglob("*.HDF"):
        match = DATE_PATTERN.search(path.name)
        if not match:
            continue
        text = match.group(1)
        parsed = date(int(text[:4]), int(text[4:6]), int(text[6:]))
        if 2015 <= parsed.year <= 2019:
            by_date[parsed].append(path)
    return by_date


def write_date_inventory(by_date: dict[date, list[Path]]) -> None:
    missing_rows = []
    summary_rows = []
    for year in range(2015, 2020):
        expected = all_dates(year)
        missing = [d for d in expected if d not in by_date]
        for d in missing:
            missing_rows.append({"year": year, "date": d.isoformat()})
        summary_rows.append(
            {
                "year": year,
                "expected_days": len(expected),
                "observed_days": len(expected) - len(missing),
                "missing_days": len(missing),
                "duplicate_dates": sum(max(0, len(by_date[d]) - 1) for d in expected),
                "first_observed_date": min((d for d in expected if d in by_date), default=""),
                "last_observed_date": max((d for d in expected if d in by_date), default=""),
            }
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(MISSING_CSV, ["year", "date"], missing_rows)
    write_csv(
        SUMMARY_CSV,
        ["year", "expected_days", "observed_days", "missing_days", "duplicate_dates", "first_observed_date", "last_observed_date"],
        summary_rows,
    )


def valid_mask(dataset: h5py.Dataset) -> np.ndarray:
    raw = dataset[:]
    fill = np.asarray(dataset.attrs.get("FillValue", [-999])).reshape(-1)[0]
    valid_range = np.asarray(dataset.attrs.get("valid_range", [])).reshape(-1)
    mask = raw != fill
    if valid_range.size >= 2:
        mask &= raw >= valid_range[0]
        mask &= raw <= valid_range[1]
    return mask


def prepare_2016(by_date: dict[date, list[Path]]) -> None:
    dates = all_dates(2016)
    sample = next((paths[0] for d, paths in by_date.items() if d.year == 2016 and paths), None)
    if sample is None:
        raise FileNotFoundError("未找到 2016 年 FY-3C HDF 文件")
    with h5py.File(sample, "r") as hdf:
        shape = hdf["VSM_A"].shape
    mask_a = np.zeros((len(dates), *shape), dtype=bool)
    mask_d = np.zeros_like(mask_a)
    rows = []
    for index, current in enumerate(dates):
        paths = sorted(by_date.get(current, []))
        status = "missing_file" if not paths else "ok"
        if paths:
            with h5py.File(paths[0], "r") as hdf:
                mask_a[index] = valid_mask(hdf["VSM_A"])
                mask_d[index] = valid_mask(hdf["VSM_D"])
        rows.append(
            {
                "date": current.isoformat(),
                "file_name": paths[0].name if paths else "",
                "file_count": len(paths),
                "status": status,
                "ascending_valid_ratio": round(float(mask_a[index].mean()), 8),
                "descending_valid_ratio": round(float(mask_d[index].mean()), 8),
                "union_valid_ratio": round(float((mask_a[index] | mask_d[index]).mean()), 8),
            }
        )
        if (index + 1) % 30 == 0 or index == len(dates) - 1:
            print(f"2016 掩膜：{index + 1}/{len(dates)}")
    np.savez_compressed(MASK_NPZ, dates=np.array([d.isoformat() for d in dates]), mask_a=mask_a, mask_d=mask_d, mask_union=mask_a | mask_d)
    write_csv(MASK_CSV, list(rows[0]), rows)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not FY_ROOT.exists():
        raise FileNotFoundError(f"FY 数据目录不存在：{FY_ROOT}")
    by_date = discover()
    write_date_inventory(by_date)
    prepare_2016(by_date)
    print(f"缺失日期清单：{MISSING_CSV}")
    print(f"年度覆盖汇总：{SUMMARY_CSV}")
    print(f"2016 有效掩膜：{MASK_NPZ}")
    print(f"2016 掩膜摘要：{MASK_CSV}")


if __name__ == "__main__":
    main()
