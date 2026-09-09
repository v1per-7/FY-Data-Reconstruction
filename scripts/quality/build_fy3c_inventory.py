# -*- coding: utf-8 -*-
"""Build file-level and daily inventories for FY-3C MWRI VSM products."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "metadata" / "fy3c_inventory.csv"
DEFAULT_DAILY_OUTPUT_FILE = PROJECT_ROOT / "metadata" / "fy3c_daily_inventory.csv"
DEFAULT_FIELD_OUTPUT_FILE = PROJECT_ROOT / "metadata" / "fy3c_inventory_fields.csv"

DATE_PATTERN = re.compile(r"_(\d{8})_")
DATASET_NAMES = ("VSM_A", "VSM_D")

FILE_FIELDS = [
    "file_name",
    "file_path",
    "date",
    "read_status",
    "error_message",
    "satellite_name",
    "sensor_name",
    "dataset_name",
    "projection_type",
    "resolution_x",
    "resolution_y",
    "resolution_unit",
    "file_data_quality",
    "vsm_a_exists",
    "vsm_a_shape",
    "vsm_a_dtype",
    "vsm_a_units",
    "vsm_a_valid_ratio",
    "vsm_d_exists",
    "vsm_d_shape",
    "vsm_d_dtype",
    "vsm_d_units",
    "vsm_d_valid_ratio",
]

DAILY_FIELDS = [
    "date",
    "file_count",
    "has_ascending",
    "has_descending",
    "ascending_valid_ratio",
    "descending_valid_ratio",
    "daily_status",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="扫描 FY-3C VSM HDF 文件并生成文件级清单、逐日汇总和字段字典。"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"待扫描目录，默认：{DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"文件级清单，默认：{DEFAULT_OUTPUT_FILE}",
    )
    parser.add_argument(
        "--daily-output-file",
        type=Path,
        default=DEFAULT_DAILY_OUTPUT_FILE,
        help=f"逐日汇总清单，默认：{DEFAULT_DAILY_OUTPUT_FILE}",
    )
    parser.add_argument(
        "--field-output-file",
        type=Path,
        default=DEFAULT_FIELD_OUTPUT_FILE,
        help=f"字段字典，默认：{DEFAULT_FIELD_OUTPUT_FILE}",
    )
    parser.add_argument(
        "--existing-dates-only",
        action="store_true",
        help="逐日清单仅输出已有文件的日期，不补齐起止日期间的缺失日期。",
    )
    return parser.parse_args()


def first_value(value: Any, default: Any = "") -> Any:
    """Convert an HDF attribute to a CSV-friendly scalar or compact string."""
    if value is None:
        return default
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return default
        if value.size == 1:
            return first_value(value.reshape(-1)[0], default)
        return "|".join(str(first_value(item, default)) for item in value.reshape(-1))
    if isinstance(value, np.generic):
        return first_value(value.item(), default)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, float):
        return round(value, 10)
    return value


def attr(attributes: h5py.AttributeManager, name: str, default: Any = "") -> Any:
    return first_value(attributes.get(name), default)


def two_values(value: Any) -> tuple[Any, Any]:
    if value is None:
        return "", ""
    array = np.asarray(value).reshape(-1)
    if array.size < 2:
        scalar = first_value(array[0]) if array.size else ""
        return scalar, scalar
    return first_value(array[0]), first_value(array[1])


def parse_product_date(file_name: str, fallback: str = "") -> date | None:
    match = DATE_PATTERN.search(file_name)
    candidate = match.group(1) if match else fallback
    if not candidate:
        return None
    candidate = str(candidate).strip()
    for date_format in ("%Y%m%d", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(candidate, date_format).date()
        except ValueError:
            continue
    return None


def project_relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def ratio(numerator: int, denominator: int) -> float | str:
    return round(numerator / denominator, 8) if denominator else ""


def dataset_summary(dataset: h5py.Dataset, prefix: str) -> dict[str, Any]:
    """Return essential structure and coverage information for one VSM dataset."""
    raw = dataset[...]
    fill_value = first_value(dataset.attrs.get("FillValue"), -999)
    valid_min, valid_max = two_values(dataset.attrs.get("valid_range"))

    valid = raw != fill_value
    if valid_min != "":
        valid &= raw >= valid_min
    if valid_max != "":
        valid &= raw <= valid_max

    total_count = int(raw.size)
    valid_count = int(valid.sum())
    return {
        f"{prefix}_exists": True,
        f"{prefix}_shape": "x".join(str(size) for size in dataset.shape),
        f"{prefix}_dtype": str(dataset.dtype),
        f"{prefix}_units": attr(dataset.attrs, "units"),
        f"{prefix}_total_count": total_count,
        f"{prefix}_valid_count": valid_count,
        f"{prefix}_valid_ratio": ratio(valid_count, total_count),
    }


def base_record(file_path: Path) -> dict[str, Any]:
    record = {field: "" for field in FILE_FIELDS}
    record.update(
        {
            "file_name": file_path.name,
            "file_path": project_relative_path(file_path),
            "read_status": "failed",
            "vsm_a_exists": False,
            "vsm_d_exists": False,
        }
    )
    product_date = parse_product_date(file_path.name)
    set_date_fields(record, product_date)
    return record


def set_date_fields(record: dict[str, Any], product_date: date | None) -> None:
    if product_date is None:
        return
    record["date"] = product_date.isoformat()


def inspect_file(file_path: Path) -> dict[str, Any]:
    record = base_record(file_path)
    try:
        with h5py.File(file_path, "r") as hdf:
            metadata_mapping = {
                "satellite_name": "Satellite Name",
                "sensor_name": "Sensor Name",
                "dataset_name": "Dataset Name",
                "projection_type": "Projection Type",
                "resolution_x": "Resolution X",
                "resolution_y": "Resolution Y",
                "resolution_unit": "Unit Of Resolution",
                "file_data_quality": "Data Quality",
            }
            for output_name, attribute_name in metadata_mapping.items():
                record[output_name] = attr(hdf.attrs, attribute_name)

            if not record["date"]:
                set_date_fields(
                    record,
                    parse_product_date("", str(attr(hdf.attrs, "Observing Beginning Date"))),
                )

            for dataset_name, prefix in zip(DATASET_NAMES, ("vsm_a", "vsm_d")):
                if dataset_name not in hdf:
                    continue
                record.update(dataset_summary(hdf[dataset_name], prefix))

            record["read_status"] = "success"
    except Exception as exc:  # Keep the inventory usable when an individual file is damaged.
        record["error_message"] = f"{type(exc).__name__}: {exc}"
    return record


def discover_hdf_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在：{input_dir}")
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".hdf"
        and path.name.upper().startswith("FY3C_")
    )


def as_int(value: Any) -> int:
    if value in (None, ""):
        return 0
    return int(value)


def build_daily_records(
    records: list[dict[str, Any]], include_missing_dates: bool
) -> list[dict[str, Any]]:
    records_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["date"]:
            records_by_date[str(record["date"])].append(record)

    if not records_by_date:
        return []

    existing_dates = sorted(datetime.strptime(item, "%Y-%m-%d").date() for item in records_by_date)
    if include_missing_dates:
        current = existing_dates[0]
        output_dates = []
        while current <= existing_dates[-1]:
            output_dates.append(current)
            current += timedelta(days=1)
    else:
        output_dates = existing_dates

    daily_records = []
    for current_date in output_dates:
        date_string = current_date.isoformat()
        day_records = records_by_date.get(date_string, [])
        successful = [item for item in day_records if item["read_status"] == "success"]
        has_a = any(item["vsm_a_exists"] is True for item in successful)
        has_d = any(item["vsm_d_exists"] is True for item in successful)

        total_a = sum(as_int(item["vsm_a_total_count"]) for item in successful)
        valid_a = sum(as_int(item["vsm_a_valid_count"]) for item in successful)
        total_d = sum(as_int(item["vsm_d_total_count"]) for item in successful)
        valid_d = sum(as_int(item["vsm_d_valid_count"]) for item in successful)
        if not day_records:
            status = "missing_both"
        elif not successful or any(item["read_status"] == "failed" for item in day_records):
            status = "read_error"
        elif has_a and has_d:
            status = "complete"
        elif has_a:
            status = "missing_descending"
        elif has_d:
            status = "missing_ascending"
        else:
            status = "missing_both"

        daily_records.append(
            {
                "date": date_string,
                "file_count": len(day_records),
                "has_ascending": has_a,
                "has_descending": has_d,
                "ascending_valid_ratio": ratio(valid_a, total_a),
                "descending_valid_ratio": ratio(valid_d, total_d),
                "daily_status": status,
            }
        )
    return daily_records


def write_csv(path: Path, fieldnames: list[str], records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def field_dictionary() -> list[dict[str, str]]:
    descriptions = {
        "file_name": ("文件信息", "HDF 文件名", "文本"),
        "file_path": ("文件信息", "相对项目根目录的路径；外部目录则记录绝对路径", "路径"),
        "date": ("日期", "产品日期，优先从文件名提取，失败时读取观测开始日期", "YYYY-MM-DD"),
        "read_status": ("读取状态", "文件是否成功打开并完成字段检查", "success/failed"),
        "error_message": ("读取状态", "读取失败时的异常类型和消息", "文本"),
        "satellite_name": ("产品元数据", "卫星名称", "文本"),
        "sensor_name": ("产品元数据", "传感器名称", "文本"),
        "dataset_name": ("产品元数据", "产品数据集名称", "文本"),
        "projection_type": ("网格元数据", "产品声明的投影或网格类型", "文本"),
        "resolution_x": ("网格元数据", "X 方向空间分辨率", "resolution_unit"),
        "resolution_y": ("网格元数据", "Y 方向空间分辨率", "resolution_unit"),
        "resolution_unit": ("网格元数据", "分辨率单位", "文本"),
        "file_data_quality": ("质量元数据", "生产方给出的文件级数据质量等级", "等级"),
        "vsm_a_exists": ("VSM_A", "是否存在升轨土壤湿度数据集", "布尔值"),
        "vsm_d_exists": ("VSM_D", "是否存在降轨土壤湿度数据集", "布尔值"),
    }

    for prefix, orbit_name in (("vsm_a", "升轨"), ("vsm_d", "降轨")):
        category = prefix.upper()
        descriptions.update(
            {
                f"{prefix}_shape": (category, f"{orbit_name}数组形状", "行x列"),
                f"{prefix}_dtype": (category, f"{orbit_name}原始数组数据类型", "NumPy dtype"),
                f"{prefix}_units": (category, f"{orbit_name}物理值单位", "文本"),
                f"{prefix}_valid_ratio": (category, f"{orbit_name}有效像元数除以总网格像元数", "0-1"),
            }
        )

    output = []
    for field_name in FILE_FIELDS:
        category, description, unit = descriptions.get(
            field_name, ("其他", field_name, "")
        )
        output.append(
            {
                "output_file": "fy3c_inventory.csv",
                "field_name": field_name,
                "category": category,
                "description": description,
                "unit_or_format": unit,
            }
        )

    daily_descriptions = {
        "file_count": ("逐日汇总", "该日期发现的 HDF 文件数", "文件"),
        "has_ascending": ("逐日汇总", "该日是否至少有一份可读的升轨数据", "布尔值"),
        "has_descending": ("逐日汇总", "该日是否至少有一份可读的降轨数据", "布尔值"),
        "ascending_valid_ratio": ("逐日汇总", "该日升轨有效像元比例", "0-1"),
        "descending_valid_ratio": ("逐日汇总", "该日降轨有效像元比例", "0-1"),
        "daily_status": (
            "逐日汇总",
            "日期状态：complete、missing_ascending、missing_descending、missing_both 或 read_error",
            "枚举",
        ),
    }
    for field_name in DAILY_FIELDS:
        if field_name in descriptions:
            category, description, unit = descriptions[field_name]
        elif field_name in daily_descriptions:
            category, description, unit = daily_descriptions[field_name]
        else:
            category, description, unit = "逐日汇总", field_name, ""
        output.append(
            {
                "output_file": "fy3c_daily_inventory.csv",
                "field_name": field_name,
                "category": category,
                "description": description,
                "unit_or_format": unit,
            }
        )
    return output


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    files = discover_hdf_files(input_dir)
    if not files:
        raise FileNotFoundError(f"没有在 {input_dir} 中找到 FY3C_*.HDF 文件")

    print(f"找到 {len(files)} 个 FY-3C HDF 文件，开始生成清单。")
    records = []
    for index, file_path in enumerate(files, start=1):
        records.append(inspect_file(file_path))
        if index == 1 or index % 20 == 0 or index == len(files):
            print(f"  已处理 {index}/{len(files)}")

    records.sort(key=lambda item: (str(item["date"]), str(item["file_name"]), str(item["file_path"])))
    daily_records = build_daily_records(
        records, include_missing_dates=not args.existing_dates_only
    )

    write_csv(args.output_file.resolve(), FILE_FIELDS, records)
    write_csv(args.daily_output_file.resolve(), DAILY_FIELDS, daily_records)
    write_csv(
        args.field_output_file.resolve(),
        ["output_file", "field_name", "category", "description", "unit_or_format"],
        field_dictionary(),
    )

    success_count = sum(item["read_status"] == "success" for item in records)
    print(f"完成：成功读取 {success_count}/{len(records)} 个文件。")
    print(f"文件级清单：{args.output_file.resolve()}")
    print(f"逐日清单：{args.daily_output_file.resolve()}")
    print(f"字段字典：{args.field_output_file.resolve()}")


if __name__ == "__main__":
    main()
