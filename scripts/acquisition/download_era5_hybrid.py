# -*- coding: utf-8 -*-
"""按月下载全年 ERA5-Land layer-1 每日土壤湿度。"""

from __future__ import annotations

import argparse
import calendar
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import requests

try:
    import cdsapi
except ImportError as exc:
    raise SystemExit("缺少 cdsapi，请先安装 requirements.txt 中的依赖。") from exc

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "ERA5_Land"
DATASET = "derived-era5-land-daily-statistics"
VARIABLE = "volumetric_soil_water_layer_1"
STATISTIC = "daily_mean"
FREQUENCY = "1_hourly"
TIME_ZONE = "utc+00:00"
DEFAULT_TIMEOUT = 120
DEFAULT_RETRIES = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按月下载全年 ERA5-Land layer-1 每日土壤湿度。")
    parser.add_argument("--year", type=int, required=True, help="下载年份，例如 2020")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start-month", type=int, default=1)
    parser.add_argument("--end-month", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="单次 HTTP 请求超时秒数")
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES, help="每个文件最大重试次数")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 1900 <= args.year <= 2100:
        raise ValueError("--year 应在 1900-2100 范围内")
    if not 1 <= args.start_month <= args.end_month <= 12:
        raise ValueError("月份范围必须满足 1 <= start <= end <= 12")
    if args.timeout <= 0 or args.retries <= 0:
        raise ValueError("--timeout 和 --retries 必须为正数")


def request_for_month(year: int, month: int) -> dict[str, Any]:
    days = [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)]
    return {
        "variable": [VARIABLE], "year": f"{year:04d}", "month": f"{month:02d}",
        "day": days, "daily_statistic": [STATISTIC], "time_zone": TIME_ZONE,
        "frequency": FREQUENCY,
    }


def verify_file(path: Path, expected_time_steps: int) -> tuple[bool, str]:
    """检查 NetCDF/HDF5 结构、变量和时间长度。"""
    try:
        with h5py.File(path, "r") as hdf:
            if "swvl1" not in hdf:
                return False, "缺少变量 swvl1"
            data = hdf["swvl1"]
            if data.ndim != 3 or data.shape[0] != expected_time_steps:
                return False, f"swvl1 形状异常：{data.shape}，预期时间步数 {expected_time_steps}"
            time_name = "valid_time" if "valid_time" in hdf else "time" if "time" in hdf else ""
            if not time_name or hdf[time_name].shape[0] != expected_time_steps:
                return False, "缺少匹配长度的 valid_time/time 坐标"
            if "latitude" not in hdf or "longitude" not in hdf:
                return False, "缺少 latitude 或 longitude 坐标"
            return True, f"swvl1={data.shape}, lat={hdf['latitude'].size}, lon={hdf['longitude'].size}"
    except (OSError, KeyError, ValueError) as exc:
        return False, f"文件结构不可读：{type(exc).__name__}: {exc}"


def submit_month(client: cdsapi.Client, year: int, month: int):
    print(f"    [提交] {year:04d}-{month:02d}，日期数={calendar.monthrange(year, month)[1]}")
    print(f"           变量={VARIABLE}，统计={STATISTIC}，频率={FREQUENCY}，时区={TIME_ZONE}")
    print("           CDS 正在生成数据，cdsapi 将等待任务完成...")
    result = client.retrieve(DATASET, request_for_month(year, month))
    url = getattr(result, "location", None)
    if not url:
        raise RuntimeError("CDS 返回结果中没有下载地址")
    size = int(getattr(result, "content_length", 0) or 0)
    print(f"    [就绪] 预期大小={size / 1024 / 1024:.2f} MiB" if size else "    [就绪] 文件大小未知")
    return url, size, client.session


def download_with_resume(url: str, expected_size: int, output_path: Path,
                         session: requests.Session, timeout: int, retries: int,
                         expected_time_steps: int) -> bool:
    part_path = output_path.with_suffix(output_path.suffix + ".part")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        ok, detail = verify_file(output_path, expected_time_steps)
        if ok:
            print(f"    [跳过] 已有完整文件：{detail}")
            return True
        print(f"    [重下] 已有文件未通过校验：{detail}")
        output_path.unlink()

    downloaded = part_path.stat().st_size if part_path.exists() else 0
    if expected_size and downloaded > expected_size:
        print(f"    [重置] 断点文件大于预期大小（{downloaded} > {expected_size}），从头下载")
        part_path.unlink()
        downloaded = 0
    for attempt in range(1, retries + 1):
        try:
            headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}
            started = time.monotonic()
            with session.get(url, headers=headers, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                if downloaded and response.status_code != 206:
                    print("    [续传] 服务器未接受 Range，将从头下载")
                    downloaded, mode = 0, "wb"
                else:
                    mode = "ab" if downloaded else "wb"
                content_length = int(response.headers.get("Content-Length", 0))
                total = expected_size or downloaded + content_length
                print(f"    [下载] 尝试 {attempt}/{retries}，起点={downloaded / 1024 / 1024:.2f} MiB")
                last_report = started
                with part_path.open(mode) as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        file.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_report >= 3:
                            pct = f", {downloaded / total * 100:.1f}%" if total else ""
                            speed = downloaded / max(now - started, 0.001) / 1024 / 1024
                            print(f"             {downloaded / 1024 / 1024:.1f} MiB{pct}，速度 {speed:.2f} MiB/s")
                            last_report = now
            if expected_size and downloaded != expected_size:
                raise IOError(f"文件大小不符：{downloaded} != {expected_size}")
            part_path.replace(output_path)
            print(f"    [完成] {output_path.name}，大小={downloaded / 1024 / 1024:.2f} MiB")
            return True
        except (requests.RequestException, OSError, IOError, ValueError) as exc:
            downloaded = part_path.stat().st_size if part_path.exists() else 0
            print(f"    [失败] 尝试 {attempt}/{retries}：{type(exc).__name__}: {exc}")
            if attempt < retries:
                wait = min(30, 2 ** (attempt - 1))
                print(f"           {wait} 秒后重试，当前断点 {downloaded / 1024 / 1024:.2f} MiB")
                time.sleep(wait)
    print(f"    [终止] 下载失败，保留断点文件：{part_path}")
    return False


def main() -> int:
    args = parse_args()
    validate_args(args)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(f"ERA5-Land 年度下载：{args.year:04d} | 月份 {args.start_month:02d}-{args.end_month:02d}")
    print(f"输出目录：{output_dir}")
    print("=" * 78)
    client = cdsapi.Client(timeout=args.timeout, quiet=False, debug=False)
    succeeded, failed = 0, []
    total_months = args.end_month - args.start_month + 1
    for index, month in enumerate(range(args.start_month, args.end_month + 1), 1):
        output_path = output_dir / f"ERA5-Land_swvl1_daily_mean_{args.year:04d}{month:02d}_global.nc"
        # External download folders may still use the historical misspelling.
        legacy_path = output_path.with_name(output_path.name.replace("swvl1", "vswl1"))
        if not output_path.exists() and not output_path.with_suffix(output_path.suffix + ".part").exists():
            if legacy_path.exists() or legacy_path.with_suffix(legacy_path.suffix + ".part").exists():
                output_path = legacy_path
                print(f"    [兼容旧命名] 继续使用已有文件或断点：{output_path.name}")
        steps = calendar.monthrange(args.year, month)[1]
        print(f"\n[{index}/{total_months}] {args.year:04d}-{month:02d}")
        try:
            url, size, session = submit_month(client, args.year, month)
            if download_with_resume(url, size, output_path, session, args.timeout, args.retries, steps):
                ok, detail = verify_file(output_path, steps)
                if not ok:
                    raise RuntimeError(f"下载后校验失败：{detail}")
                print(f"    [校验通过] {detail}")
                succeeded += 1
            else:
                failed.append(f"{args.year:04d}-{month:02d}")
        except Exception as exc:
            failed.append(f"{args.year:04d}-{month:02d}")
            print(f"    [月份失败] {type(exc).__name__}: {exc}")
    print("\n" + "=" * 78)
    print(f"年度任务结束：成功 {succeeded} 个月，失败 {len(failed)} 个月。")
    if failed:
        print("失败月份：" + ", ".join(failed))
        return 1
    print("所有请求月份均已下载并通过结构校验。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
