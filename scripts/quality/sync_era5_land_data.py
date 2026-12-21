"""Consolidate verified 2014--2020 ERA5-Land annual files in project data.

Reads the external source without changing it. Compares every overlapping
swvl1 value with existing project fragments before replacing them. Requires
--apply for copying/deleting; the manifest preserves hashes and comparisons.
No regridding, bias fitting, EH experiment or hardware monitoring is run.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = Path(r"D:\风云数据\ERA5-land_VSM")
DEFAULT_DESTINATION = ROOT / "data/ERA5_Land"
MANIFEST = ROOT / "metadata/era5_land_data_sync_20261116.json"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def string(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def timestamps(handle):
    name = "valid_time" if "valid_time" in handle else "time"
    unit, origin = string(handle[name].attrs["units"]).split(" since ", 1)
    seconds = {"days": 86400, "hours": 3600, "seconds": 1}[unit.strip()]
    base = datetime.fromisoformat(origin.replace(" UTC", "").rstrip("Z"))
    return [base + timedelta(seconds=float(value) * seconds) for value in handle[name][:]]


def inspect(path, *, year=None):
    with h5py.File(path, "r") as handle:
        variable = handle["swvl1"]
        times = timestamps(handle)
        assert variable.shape == (len(times), 1801, 3600), str(path)
        assert string(variable.attrs["units"]) == "m**3 m**-3", str(path)
        assert len(set(times)) == len(times)
        assert all(b - a == timedelta(days=1) for a, b in zip(times, times[1:]))
        if year is not None:
            expected = (date(year + 1, 1, 1) - date(year, 1, 1)).days
            assert len(times) == expected and times[0] == datetime(year, 1, 1)
            assert times[-1] == datetime(year, 12, 31)
        # Decode real chunks at three time positions to catch unreadable payload.
        for index in sorted({0, len(times) // 2, len(times) - 1}):
            sample = variable[index, 850:855, 1800:1805]
            assert sample.shape == (5, 5) and not np.isinf(sample).any()
        return dict(path=str(path), bytes=path.stat().st_size,
                    first_date=times[0].date().isoformat(), last_date=times[-1].date().isoformat(),
                    days=len(times), variable="swvl1", units="m**3 m**-3",
                    shape=list(variable.shape), consecutive_daily=True,
                    latitude=handle["latitude"][:].tolist(), longitude=handle["longitude"][:].tolist(),
                    history=string(handle.attrs.get("history", "")), sample_payload_readable=True)


def public_info(info):
    return {key: value for key, value in info.items() if key not in ("latitude", "longitude")}


def compare_values(old, annual):
    """Compare full overlapping arrays, including matching NaN masks.

    Read all overlap dates in small spatial tiles; a larger HDF5 chunk cache
    prevents one-day reads repeatedly decompressing 41-day annual chunks.
    """
    cache_bytes = 160 * 1024 * 1024
    with h5py.File(old, "r", rdcc_nbytes=cache_bytes) as previous, h5py.File(annual, "r", rdcc_nbytes=cache_bytes) as current:
        for coordinate in ("latitude", "longitude"):
            np.testing.assert_array_equal(previous[coordinate][:], current[coordinate][:])
        old_times, new_times = timestamps(previous), timestamps(current)
        lookup = {stamp: index for index, stamp in enumerate(new_times)}
        indices = [lookup[stamp] for stamp in old_times]
        assert indices == list(range(indices[0], indices[-1] + 1))
        old_ds, new_ds = previous["swvl1"], current["swvl1"]
        unequal = finite_pairs = missing_mask_mismatch = nonzero_finite = 0
        sum_square = sum_difference = 0.0
        maximum = 0.0
        first, last = indices[0], indices[-1] + 1
        # At most about 60 MB per array (365 x 100 x 400 x float32).
        for top in range(0, old_ds.shape[1], 100):
            for left in range(0, old_ds.shape[2], 400):
                region = (slice(top, min(top + 100, old_ds.shape[1])), slice(left, min(left + 400, old_ds.shape[2])))
                a = old_ds[(slice(None), *region)]
                b = new_ds[(slice(first, last), *region)]
                finite_a, finite_b = np.isfinite(a), np.isfinite(b)
                same = (a == b) | (np.isnan(a) & np.isnan(b))
                unequal += int((~same).sum())
                missing_mask_mismatch += int((finite_a != finite_b).sum())
                both = finite_a & finite_b
                finite_pairs += int(both.sum())
                if not same.all():
                    differences = b[both].astype(np.float64) - a[both].astype(np.float64)
                    nonzero_finite += int(np.count_nonzero(differences))
                    if len(differences):
                        maximum = max(maximum, float(np.abs(differences).max()))
                        sum_difference += float(differences.sum())
                        sum_square += float(np.dot(differences, differences))
            print(f"  Compared {old.name}: latitude rows {min(top+100, old_ds.shape[1])}/{old_ds.shape[1]}", flush=True)
    return dict(comparison="every overlapping swvl1 element; exact equality, NaNs equal",
                overlap_days=len(old_times), total_elements=int(old_ds_shape_product(len(old_times))),
                exact_values_equal=unequal == 0, unequal_elements=unequal,
                finite_pair_count=finite_pairs, missing_mask_mismatch=missing_mask_mismatch,
                differing_finite_values=nonzero_finite, max_absolute_difference=maximum,
                mean_new_minus_old=sum_difference / finite_pairs if finite_pairs else None,
                rmse_difference=(sum_square / finite_pairs) ** .5 if finite_pairs else None)


def old_ds_shape_product(days):
    return days * 1801 * 3600


def save(manifest):
    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, MANIFEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    source, destination = args.source.resolve(), args.destination.resolve()
    # Deletions are restricted to this explicitly named project data folder.
    if destination != DEFAULT_DESTINATION.resolve() or destination.parent != (ROOT / "data").resolve():
        raise ValueError("Destination must be the project's exact data/ERA5_Land folder")
    sources = {}
    for path in sorted(source.glob("derived-era5-land-daily-statistics_*.nc*")):
        match = re.fullmatch(r"derived-era5-land-daily-statistics_(20\d{2})0101_\1(?:1231)\.nc(?:\.nc)?", path.name)
        if match and 2014 <= int(match[1]) <= 2020:
            year = int(match[1])
            if year in sources:
                raise ValueError(f"Duplicate source year {year}")
            sources[year] = path
    assert set(sources) == set(range(2014, 2021)), sources
    existing = sorted(destination.glob("*.nc"))
    source_info = {year: inspect(path, year=year) for year, path in sources.items()}
    first_info = source_info[2014]
    for info in source_info.values():
        assert info["latitude"] == first_info["latitude"] and info["longitude"] == first_info["longitude"]
    old_info = {str(path): inspect(path) for path in existing}
    if not args.apply:
        print(json.dumps(dict(source_files={str(y): public_info(i) for y, i in source_info.items()},
                              existing_files=[public_info(i) for i in old_info.values()]), ensure_ascii=False, indent=2))
        return
    required = sum(path.stat().st_size for year, path in sources.items()
                   if not (destination / f"ERA5-Land_swvl1_daily_mean_{year}_global.nc").exists())
    if shutil.disk_usage(destination).free < required + 1024**3:
        raise OSError("Insufficient free space for verified annual copies")
    manifest = dict(status="comparing", date="2026-11-16", source_root=str(source),
                    destination=str(destination), external_source_unchanged=True,
                    variable="swvl1", years=list(range(2014, 2021)), expected_days=2557,
                    annual_files=[], replaced_fragments=[])
    save(manifest)
    source_hashes = {}
    for year, path in sources.items():
        source_hashes[year] = digest(path)
        record = public_info(source_info[year])
        record.update(year=year, sha256=source_hashes[year],
                      project_path=str(destination / f"ERA5-Land_swvl1_daily_mean_{year}_global.nc"))
        manifest["annual_files"].append(record)
    save(manifest)
    # All old contents are compared before any deletion or replacement occurs.
    for path in existing:
        info = old_info[str(path)]
        year = int(info["first_date"][:4])
        assert year in sources and info["last_date"].startswith(str(year))
        checksum = digest(path)
        comparison = dict(exact_values_equal=True, comparison="SHA256 identical entire file") if checksum == source_hashes[year] else compare_values(path, sources[year])
        if not comparison["exact_values_equal"]:
            raise ValueError(f"Overlapping values differ: {path}; old files kept. {comparison}")
        record = public_info(info)
        record.update(sha256=checksum, replacement_year=year, comparison=comparison)
        manifest["replaced_fragments"].append(record)
        save(manifest)
        print(f"  Verified legacy file: {path.name}", flush=True)
    manifest["status"] = "copying"
    save(manifest)
    for record in manifest["annual_files"]:
        path, target = Path(record["path"]), Path(record["project_path"])
        assert target.parent == destination
        if target.exists():
            if digest(target) != record["sha256"]:
                raise ValueError(f"Refusing to overwrite different annual file: {target}")
            record["action"] = "retained_identical_annual_file"
        else:
            staging = target.with_suffix(".nc.copying")
            shutil.copy2(path, staging)
            if digest(staging) != record["sha256"]:
                raise OSError(f"Copied file checksum mismatch: {staging}")
            os.replace(staging, target)
            record["action"] = "copied_and_standardized_filename"
        verified = inspect(target, year=record["year"])
        assert verified["days"] == record["days"]
        record["verified"] = True
        save(manifest)
        print(f"  Annual file ready: {record['year']} ({record['days']} dates)", flush=True)
    annual_paths = {Path(record["project_path"]) for record in manifest["annual_files"]}
    manifest["status"] = "removing_verified_duplicates"
    save(manifest)
    for record in manifest["replaced_fragments"]:
        path = Path(record["path"]).resolve()
        if path not in annual_paths:
            assert path.parent == destination and record["comparison"]["exact_values_equal"]
            assert digest(path) == record["sha256"]
            path.unlink()  # Explicitly authorized, non-recursive, exact path only.
            record["action"] = "removed_verified_redundant_fragment"
        else:
            record["action"] = "retained_as_canonical_annual_file"
    final_paths = set(destination.glob("*.nc"))
    assert final_paths == annual_paths
    manifest.update(status="complete", final_files=len(final_paths),
                    final_bytes=sum(path.stat().st_size for path in final_paths),
                    available_dates=sum(record["days"] for record in manifest["annual_files"]),
                    missing_dates=[], duplicate_dates=0)
    save(manifest)
    print(f"COMPLETE: {len(final_paths)} annual files, {manifest['available_dates']} daily dates; external files unchanged.", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
