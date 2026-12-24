"""Decode original HDF and combine the two int16 orbits in cached windows."""

import numpy as np


def valid_physical_values(dataset, raw):
    fill = np.asarray(dataset.attrs["FillValue"]).reshape(-1)[0]
    valid_range = np.asarray(dataset.attrs["valid_range"]).reshape(-1)
    slope = float(np.asarray(dataset.attrs["Slope"]).reshape(-1)[0])
    intercept = float(np.asarray(dataset.attrs["Intercept"]).reshape(-1)[0])
    valid = (raw != fill) & (raw >= valid_range[0]) & (raw <= valid_range[1])
    values = raw.astype(np.float32) * slope + intercept
    values[~valid] = np.nan
    return values


def orbit_composite(hdf):
    a_ds, d_ds = hdf["VSM_A"], hdf["VSM_D"]
    a, d = valid_physical_values(a_ds, a_ds[:]), valid_physical_values(d_ds, d_ds[:])
    av, dv = np.isfinite(a), np.isfinite(d)
    result = np.full(a.shape, np.nan, np.float32)
    result[av & ~dv] = a[av & ~dv]
    result[dv & ~av] = d[dv & ~av]
    both = av & dv
    result[both] = (a[both] + d[both]) * 0.5
    return result


def composite(x):
    """Merge A/D in thousandths. Negative codes are missing; zero is valid."""
    ok = x >= 0
    return np.where(
        ok.any(-1), np.maximum(x, 0).sum(-1) / np.maximum(1, ok.sum(-1)) * 0.001, np.nan
    ).astype("f")
