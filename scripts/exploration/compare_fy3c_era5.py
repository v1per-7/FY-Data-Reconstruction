# -*- coding: utf-8 -*-
"""FY-3C 与 ERA5-Land 的最小空间对比流程。

先运行单日模式，再运行 2016 年 1 月模式。ERA5 通过 FY 网格中心的
EASE-Grid 初步坐标映射到 25 km 网格；正式产品前需替换为官方网格参数。
"""

from __future__ import annotations

import argparse
import csv
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FY_DIR = PROJECT_ROOT / "data" / "FY3C_VSM_2016"
ERA5_DIR = PROJECT_ROOT / "data" / "ERA5_Land"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "fy3c_era5_2016"
ERA5_FILE = ERA5_DIR / "ERA5-Land_vswl1_daily_mean_2016_global.nc"
FY_DATE_PATTERN = re.compile(r"_(\d{8})_")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="比较 FY-3C 与 ERA5-Land 的日/月空间格局。")
    p.add_argument("--mode", choices=("day", "month"), default="day")
    p.add_argument("--date", default="2016-01-15", help="单日模式日期，YYYY-MM-DD")
    p.add_argument("--month", default="2016-01", help="月模式月份，YYYY-MM")
    return p.parse_args()


def decode_fy(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    with h5py.File(path, "r") as hdf:
        arrays = []
        for name in ("VSM_A", "VSM_D"):
            ds = hdf[name]
            raw = ds[:].astype(np.float32)
            fill = float(np.asarray(ds.attrs.get("FillValue", [-999])).reshape(-1)[0])
            slope = float(np.asarray(ds.attrs.get("Slope", [1])).reshape(-1)[0])
            intercept = float(np.asarray(ds.attrs.get("Intercept", [0])).reshape(-1)[0])
            valid_range = np.asarray(ds.attrs.get("valid_range", [])).reshape(-1)
            valid = raw != fill
            if valid_range.size >= 2:
                valid &= raw >= valid_range[0]
                valid &= raw <= valid_range[1]
            values = raw * slope + intercept
            arrays.append(np.where(valid, values, np.nan))
        attrs = {key: hdf.attrs[key] for key in hdf.attrs.keys()}
    a, d = arrays
    combined = np.where(np.isfinite(a) & np.isfinite(d), (a + d) / 2, np.where(np.isfinite(a), a, d))
    return combined, np.isfinite(combined), attrs


def locate_fy_file(current_date: date) -> Path | None:
    token = current_date.strftime("%Y%m%d")
    matches = sorted(FY_DIR.glob(f"*_{token}_*.HDF"))
    return matches[0] if matches else None


def fy_grid_from_attrs(attrs: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build provisional FY grid centers using EPSG:6933 (EASE-Grid 2.0)."""
    left = float(np.asarray(attrs["Left-Bottom X"]).reshape(-1)[0])
    right = float(np.asarray(attrs["Right-Bottom X"]).reshape(-1)[0])
    bottom = float(np.asarray(attrs["Left-Bottom Y"]).reshape(-1)[0])
    top = float(np.asarray(attrs["Left-Top Y"]).reshape(-1)[0])
    rows, cols = shape
    forward = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    inverse = Transformer.from_crs("EPSG:6933", "EPSG:4326", always_xy=True)
    x_left = forward.transform(left, 0.0)[0]
    x_right = forward.transform(right, 0.0)[0]
    y_bottom = forward.transform(0.0, bottom)[1]
    y_top = forward.transform(0.0, top)[1]
    x = np.linspace(x_left, x_right, cols)
    y = np.linspace(y_top, y_bottom, rows)
    xx, yy = np.meshgrid(x, y)
    lon, lat = inverse.transform(xx, yy)
    return x, y, lon, lat


def load_era5_month(hdf: h5py.File, year: int, month: int) -> tuple[dict[date, np.ndarray], np.ndarray, np.ndarray]:
    time_name = "valid_time" if "valid_time" in hdf else "time"
    time_var = hdf[time_name]
    units = time_var.attrs.get("units", b"")
    units = units.decode() if isinstance(units, bytes) else str(units)
    origin = datetime.strptime(units.split("since", 1)[1].strip().split(" ", 1)[0], "%Y-%m-%d").date()
    values = [origin + timedelta(days=int(value)) for value in time_var[:]]
    lat = np.asarray(hdf["latitude"][:], dtype=np.float64)
    lon = np.asarray(hdf["longitude"][:], dtype=np.float64)
    lon = ((lon + 180) % 360) - 180
    order = np.argsort(lon)
    indices = [i for i, value in enumerate(values) if value.year == year and value.month == month]
    return {values[i]: np.asarray(hdf["swvl1"][i, :, :], dtype=np.float32)[:, order] for i in indices}, lat, lon[order]


def interpolate_to_fy(era5: np.ndarray, era_lat: np.ndarray, era_lon: np.ndarray, fy_lon: np.ndarray, fy_lat: np.ndarray) -> np.ndarray:
    valid = np.isfinite(era5)
    safe = np.where(valid, era5, np.nan)
    interpolator = RegularGridInterpolator((era_lat, era_lon), safe, bounds_error=False, fill_value=np.nan)
    points = np.column_stack((fy_lat.ravel(), fy_lon.ravel()))
    return interpolator(points).reshape(fy_lat.shape).astype(np.float32)


def metrics(fy: np.ndarray, era: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    ok = mask & np.isfinite(fy) & np.isfinite(era)
    n = int(ok.sum())
    if n == 0:
        return {"common_valid_pixels": 0, "correlation": np.nan, "bias": np.nan, "rmse": np.nan, "ubrmse": np.nan}
    x, y = fy[ok].astype(float), era[ok].astype(float)
    bias = float(np.mean(y - x))
    rmse = float(np.sqrt(np.mean((y - x) ** 2)))
    ubrmse = float(np.sqrt(np.mean(((y - np.mean(y)) - (x - np.mean(x))) ** 2)))
    corr = float(np.corrcoef(x, y)[0, 1]) if n > 1 and np.std(x) > 0 and np.std(y) > 0 else np.nan
    return {"common_valid_pixels": n, "correlation": corr, "bias": bias, "rmse": rmse, "ubrmse": ubrmse}


def save_figure(label: str, fy: np.ndarray, era: np.ndarray, mask: np.ndarray, fy_lon: np.ndarray, fy_lat: np.ndarray, result: dict) -> None:
    era_masked = np.where(mask, era, np.nan)
    difference = np.where(mask, era - fy, np.nan)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    fields = [(fy, "FY-3C combined VSM", "viridis", (0, 0.7)), (era, "ERA5-Land on provisional FY grid", "viridis", (0, 0.7)), (difference, "ERA5 - FY difference", "RdBu_r", (-0.4, 0.4)), (mask.astype(float), "FY valid mask", "gray", (0, 1)), (era_masked, "ERA5 masked by FY validity", "viridis", (0, 0.7))]
    extent = [float(np.nanmin(fy_lon)), float(np.nanmax(fy_lon)), float(np.nanmin(fy_lat)), float(np.nanmax(fy_lat))]
    for ax, (field, title, cmap, limits) in zip(axes.flat, fields):
        image = ax.imshow(field, origin="upper", extent=extent, cmap=cmap, vmin=limits[0], vmax=limits[1], aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("Longitude (degree)")
        ax.set_ylabel("Latitude (degree)")
        fig.colorbar(image, ax=ax, shrink=0.8)
    axes.flat[-1].axis("off")
    fig.suptitle(f"FY-3C and ERA5-Land preliminary comparison: {label}\n" + f"r={result['correlation']:.3f}, Bias(ERA5-FY)={result['bias']:.4f}, RMSE={result['rmse']:.4f}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"fy3c_era5_{label.replace('-', '')}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"图像：{path}")


def run_day(current_date: date) -> dict:
    fy_path = locate_fy_file(current_date)
    if fy_path is None:
        raise FileNotFoundError(f"FY-3C 缺少日期：{current_date}")
    fy, fy_mask, attrs = decode_fy(fy_path)
    _, _, fy_lon, fy_lat = fy_grid_from_attrs(attrs, fy.shape)
    with h5py.File(ERA5_FILE, "r") as hdf:
        era, era_lat, era_lon = load_era5_day(hdf, current_date)
    era_on_fy = interpolate_to_fy(era, era_lat, era_lon, fy_lon, fy_lat)
    result = metrics(fy, era_on_fy, fy_mask)
    save_figure(current_date.isoformat(), fy, era_on_fy, fy_mask, fy_lon, fy_lat, result)
    return {"date": current_date.isoformat(), **result}


def run_month(year: int, month: int) -> list[dict]:
    start = date(year, month, 1)
    end = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    rows = []
    with h5py.File(ERA5_FILE, "r") as hdf:
        era_days, era_lat, era_lon = load_era5_month(hdf, year, month)
    current = start
    while current < end:
        if locate_fy_file(current):
            print(f"处理 {current}")
            fy_path = locate_fy_file(current)
            fy, fy_mask, attrs = decode_fy(fy_path)
            _, _, fy_lon, fy_lat = fy_grid_from_attrs(attrs, fy.shape)
            era_on_fy = interpolate_to_fy(era_days[current], era_lat, era_lon, fy_lon, fy_lat)
            result = metrics(fy, era_on_fy, fy_mask)
            save_figure(current.isoformat(), fy, era_on_fy, fy_mask, fy_lon, fy_lat, result)
            rows.append({"date": current.isoformat(), **result})
        else:
            print(f"跳过 {current}：FY-3C 文件缺失")
        current += timedelta(days=1)
    if rows:
        path = OUTPUT_DIR / f"metrics_{year:04d}{month:02d}.csv"
        write_csv(path, list(rows[0]), rows)
        print(f"统计表：{path}")
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if not ERA5_FILE.exists():
        raise FileNotFoundError(f"ERA5 文件不存在：{ERA5_FILE}")
    if args.mode == "day":
        result = run_day(datetime.strptime(args.date, "%Y-%m-%d").date())
        print(result)
    else:
        year, month = (int(x) for x in args.month.split("-"))
        rows = run_month(year, month)
        print(f"月度完成：{len(rows)} 天")


if __name__ == "__main__":
    main()
