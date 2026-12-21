"""Year-long FY/ERA5 preparation; provisional EPSG:6933 conservative remapping."""
from __future__ import annotations

from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import re
import time

import h5py
import numpy as np
from pyproj import Transformer
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
SHAPE = (586, 1383)
SEED = 20261116


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def year_dates(year):
    return [date(year, 1, 1) + timedelta(days=i) for i in range(365)]


def decode_composite(handle):
    arrays = []
    for name in ('VSM_A', 'VSM_D'):
        ds = handle[name]
        raw = ds[:]
        fill = np.asarray(ds.attrs['FillValue']).item()
        low, high = np.asarray(ds.attrs['valid_range']).ravel()
        slope = float(np.asarray(ds.attrs['Slope']).item())
        intercept = float(np.asarray(ds.attrs['Intercept']).item())
        valid = (raw != fill) & (raw >= low) & (raw <= high)
        arrays.append(np.where(valid, raw.astype(np.float32)*slope+intercept, np.nan))
    a, d = arrays
    return np.where(np.isfinite(a) & np.isfinite(d), (a+d)*.5, np.where(np.isfinite(a), a, d))


def edge_overlap(destination_edges, source_edges):
    """Intersection widths for two monotonic 1D cell partitions."""
    assert np.all(np.diff(destination_edges) > 0) and np.all(np.diff(source_edges) > 0)
    rows, cols, weights = [], [], []
    for i, (left, right) in enumerate(zip(destination_edges[:-1], destination_edges[1:])):
        start = max(0, np.searchsorted(source_edges, left, side='right')-1)
        stop = min(len(source_edges)-1, np.searchsorted(source_edges, right, side='left'))
        for j in range(start, stop):
            overlap = min(right, source_edges[j+1])-max(left, source_edges[j])
            if overlap > 0:
                rows.append(i); cols.append(j); weights.append(overlap)
    return csr_matrix((weights, (rows, cols)), shape=(len(destination_edges)-1, len(source_edges)-1))


def provisional_grid(attrs):
    scalar = lambda name: float(np.asarray(attrs[name]).item())
    forward = Transformer.from_crs(4326, 6933, always_xy=True)
    inverse = Transformer.from_crs(6933, 4326, always_xy=True)
    x = np.linspace(forward.transform(scalar('Left-Top X'), 0)[0],
                    forward.transform(scalar('Right-Top X'), 0)[0], SHAPE[1])
    y = np.linspace(forward.transform(0, scalar('Left-Top Y'))[1],
                    forward.transform(0, scalar('Left-Bottom Y'))[1], SHAPE[0])
    dx, dy = x[1]-x[0], y[0]-y[1]
    xe = np.r_[x-dx/2, x[-1]+dx/2]
    # Area weights use south-to-north cells, restored to north-first afterwards.
    ye = np.r_[y[::-1]-dy/2, y[0]+dy/2]
    lon = inverse.transform(x, np.zeros_like(x))[0]
    lat = inverse.transform(np.zeros_like(y), y)[1]
    return x, y, lon, lat, xe, ye


def aggregation_operators(attrs, era_lat, era_lon):
    x, y, lon, lat, xe, ye = provisional_grid(attrs)
    # Represent longitude cells across the seam by periodic copies. No missing
    # half cell at +/-180 and no interpolated ocean values are introduced.
    source_lon = ((era_lon + 180) % 360)-180
    order = np.argsort(source_lon)
    source_lon = source_lon[order]
    lon_edges = np.r_[source_lon-.05, source_lon[-1]+.05]
    # Extra seam cells are copies of the last and first native source cells.
    extended_edges = np.r_[lon_edges[0]-.1, lon_edges, lon_edges[-1]+.1]
    latitude_edges = np.clip(np.r_[era_lat[::-1]-.05, era_lat[0]+.05], -90, 90)
    transform = Transformer.from_crs(4326, 6933, always_xy=True)
    sx = transform.transform(extended_edges, np.zeros_like(extended_edges))[0]
    # PROJ wraps longitudes outside 180 unless force_over is enabled.
    transform = Transformer.from_crs(4326, 6933, always_xy=True, force_over=True)
    sx = transform.transform(extended_edges, np.zeros_like(extended_edges))[0]
    sy = transform.transform(np.zeros_like(latitude_edges), latitude_edges)[1]
    wx, wy = edge_overlap(xe, sx), edge_overlap(ye, sy)
    return wx, wy, order, (x, y, lon, lat)


def aggregate_day(values, wx, wy, order):
    ordered = values[::-1, :][:, order]
    ordered = np.column_stack((ordered[:, -1], ordered, ordered[:, 0]))
    finite = np.isfinite(ordered)
    denominator = (wx @ (wy @ finite.astype(np.float64)).T).T
    numerator = (wx @ (wy @ np.where(finite, ordered, 0).astype(np.float64)).T).T
    area = np.asarray(wy.sum(axis=1)).ravel()[:, None] * np.asarray(wx.sum(axis=1)).ravel()[None, :]
    fraction = np.divide(denominator, area, out=np.zeros_like(denominator), where=area > 0)
    result = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    result[fraction < .5] = np.nan  # Require >=50% of cell area represented by finite ERA land.
    return result[::-1].astype(np.float32), fraction[::-1].astype(np.float32)


def era5_source(year):
    local = ROOT / f'data/ERA5_Land/ERA5-Land_swvl1_daily_mean_{year}_global.nc'
    if local.is_file():
        return local
    manifest = ROOT / 'metadata/era5_land_data_sync_20261116.json'
    records = json.loads(manifest.read_text(encoding='utf-8-sig'))['annual_files']
    record = next(row for row in records if row['year'] == year and row['verified'])
    source = Path(record['path'])
    if not source.is_file():
        raise FileNotFoundError(f'ERA5-Land {year} missing from {local} and {source}')
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != record['sha256']:
            raise ValueError(f'ERA5-Land {year} does not match the verified manifest')
    return source


def prepare_data(output):
    output = Path(output)
    cache = output / 'details/data'
    cache.mkdir(parents=True, exist_ok=True)
    status = cache / 'prepared.json'
    required = ['grid.npz', 'era_land_fraction.npy', 'fy_2018.npy', 'fy_2019.npy',
                'era_2018.npy', 'era_2019.npy']
    if status.exists() and all((cache / name).is_file() for name in required):
        info = json.loads(status.read_text(encoding='utf-8'))
        if info.get('complete'):
            log('Using completed, immutable run data cache.')
            return info
    sources = {year: era5_source(year) for year in (2018, 2019)}
    status.unlink(missing_ok=True)
    records = {}
    attrs = None
    for year in (2018, 2019):
        folder = ROOT / f'data/FY3C_VSM_{year}'
        lookup = {}
        for path in sorted(folder.glob('*.HDF')):
            token = re.search(r'_(\d{8})_', path.name)[1]
            if token in lookup:
                raise ValueError(f'Duplicate FY date {token}')
            lookup[token] = path
        fy = np.lib.format.open_memmap(cache / f'fy_{year}.npy', mode='w+', dtype=np.float32, shape=(365, *SHAPE))
        fy[:] = np.nan
        missing = []
        for i, current in enumerate(year_dates(year)):
            path = lookup.get(current.strftime('%Y%m%d'))
            if path is None:
                missing.append(current.isoformat()); continue
            with h5py.File(path, 'r') as handle:
                if attrs is None:
                    attrs = dict(handle.attrs)
                assert handle['VSM_A'].shape == SHAPE
                fy[i] = decode_composite(handle)
            if (i+1) % 60 == 0:
                log(f'FY {year}: {i+1}/365 dates decoded')
        fy.flush()
        records[str(year)] = dict(files=len(lookup), missing_dates=missing,
                                  observed_pixel_days=int(np.isfinite(fy).sum()))
        del fy
    source_records = {}
    for year in (2018, 2019):
        path = sources[year]
        era = np.lib.format.open_memmap(cache / f'era_{year}.npy', mode='w+', dtype=np.float32, shape=(365, *SHAPE))
        with h5py.File(path, 'r', rdcc_nbytes=64*1024**2) as handle:
            assert handle['swvl1'].shape == (365, 1801, 3600)
            assert np.array_equal(handle['valid_time'][:], np.arange(365))
            units = handle['valid_time'].attrs['units']
            if isinstance(units, bytes): units = units.decode()
            assert units.startswith(f'days since {year}-01-01')
            wx, wy, order, grid = aggregation_operators(attrs, handle['latitude'][:], handle['longitude'][:])
            # Annual HDF chunks span 41 days. Read each temporal chunk once.
            for first in range(0, 365, 41):
                block = handle['swvl1'][first:min(first+41, 365)]
                for local, values in enumerate(block):
                    daily, fraction = aggregate_day(values, wx, wy, order)
                    era[first+local] = daily
                    if first == local == 0 and year == 2018:
                        np.save(cache / 'era_land_fraction.npy', fraction)
                del block
                log(f'ERA5 {year}: area aggregated {min(first+41,365)}/365 dates')
        era.flush(); del era
        source_records[str(year)] = dict(path=str(path), bytes=path.stat().st_size)
    x, y, lon, lat = grid
    # Fixed domain comes only from the development year, not 2019 labels.
    fy18 = np.load(cache / 'fy_2018.npy', mmap_mode='r')
    counts = np.isfinite(fy18).sum(axis=0)
    fraction = np.load(cache / 'era_land_fraction.npy')
    domain = counts > 0
    yy, xx = np.meshgrid(lat, lon, indexing='ij')
    regions = (np.digitize(yy, [-30, 0, 30])*6 + np.clip(((xx+180)//60).astype(int),0,5)).astype(np.int16)
    np.savez_compressed(cache / 'grid.npz', x=x, y=y, latitude=lat, longitude=lon,
                        region=regions, domain=domain, observed_days_2018=counts.astype(np.uint16))
    first18 = np.isfinite(fy18[0])
    north_overlap = float(np.mean((fraction >= .5)[first18]))
    flipped_overlap = float(np.mean((fraction[::-1] >= .5)[first18]))
    info = dict(complete=True, years=records, era5_sources=source_records,
                grid='PROVISIONAL EPSG:6933; HDF corner coordinates interpreted as pixel centers; north-first rows',
                grid_officially_confirmed=False, area_aggregation='exact separable projected cell intersection; NaN-aware land mean; minimum finite land fraction 0.5',
                x_spacing_m=float(x[1]-x[0]), y_spacing_m=float(y[0]-y[1]),
                domain_pixels=int(domain.sum()), domain_definition='at least one valid composite FY observation in 2018; NOT independent land/suitability mask',
                north_first_land_agreement=north_overlap, flipped_land_agreement=flipped_overlap,
                physical_valid_range=[0.,1.00000005], composition='mean if both valid; otherwise keep the available orbit',
                input_files_fingerprint=hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())
    write_json(status, info)
    log(f'Data ready: domain={domain.sum():,}; north-first ERA land agreement={north_overlap:.4f}')
    return info


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare_data(parser.parse_args().output)
