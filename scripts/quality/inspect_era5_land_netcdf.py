# -*- coding: utf-8 -*-
import os, sys
from pathlib import Path

p = str(Path(__file__).resolve().parents[2] / "data/ERA5_Land/ERA5-Land_swvl1_daily_mean_2016_global.nc")
print("exists:", os.path.exists(p))
if os.path.exists(p):
    print("size_MB: %.2f" % (os.path.getsize(p)/1024/1024))
    with open(p, "rb") as f:
        head = f.read(8)
    print("magic bytes:", head)

# which libs are available
libs = {}
for name in ["numpy", "netCDF4", "xarray", "scipy", "h5py", "pandas"]:
    try:
        __import__(name); libs[name] = True
    except Exception as e:
        libs[name] = False
print("available libs:", libs)

def show_time(raw, units, calendar):
    import numpy as np
    print("  time dtype:", raw.dtype, "shape:", raw.shape)
    print("  first5:", np.asarray(raw[:5]).tolist())
    print("  last5 :", np.asarray(raw[-5:]).tolist())
    print("  units:", units, "| calendar:", calendar)
    # manual decode hours/days since a reference
    if units:
        u = units.lower()
        try:
            import datetime as dt
            base_str = units.split("since")[-1].strip()
            # try common formats
            ref = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
                try:
                    ref = dt.datetime.strptime(base_str[:19] if "%" in fmt and fmt.endswith("%S") else base_str[:10], fmt); break
                except Exception:
                    ref = None
            if ref is not None:
                arr = np.asarray(raw[:5], dtype=float)
                if "hour" in u:
                    dec = [ref + dt.timedelta(hours=float(v)) for v in arr]
                elif "day" in u:
                    dec = [ref + dt.timedelta(days=float(v)) for v in arr]
                else:
                    dec = None
                if dec: print("  decoded first5:", [d.strftime("%Y-%m-%d %H:%M") for d in dec])
        except Exception as e:
            print("  manual decode failed:", e)

# work around HDF5/netCDF4 inability to open non-ASCII paths on Windows:
# chdir into the (Chinese-named) folder and open by ASCII basename only
_dir = os.path.dirname(p)
os.chdir(_dir)
p = os.path.basename(p)

if libs["netCDF4"]:
    import netCDF4 as nc
    ds = nc.Dataset(p)
    print("\n=== via netCDF4 ===")
    print("dimensions:", {k: len(v) for k, v in ds.dimensions.items()})
    print("variables:", list(ds.variables.keys()))
    for vn, v in ds.variables.items():
        print(f"  - {vn}: dims={v.dimensions} shape={v.shape} dtype={v.dtype} attrs={{ {', '.join(f'{a}={getattr(v,a)!r}' for a in v.ncattrs())} }}")
    tname = "time" if "time" in ds.variables else ("valid_time" if "valid_time" in ds.variables else None)
    if tname:
        tv = ds.variables[tname]
        show_time(tv[:], tv.units if hasattr(tv,"units") else None, getattr(tv,"calendar",None))
        try:
            print("  num2date first3:", [str(x) for x in nc.num2date(tv[:3], tv.units, getattr(tv,"calendar","standard"))])
        except Exception as e:
            print("  num2date failed:", e)
    ds.close()
elif libs["xarray"]:
    import xarray as xr
    ds = xr.open_dataset(p)
    print("\n=== via xarray ===")
    print(ds)
    print("\ncoords:", list(ds.coords))
    if "time" in ds.coords:
        t = ds["time"]
        print("time first5:", t.values[:5])
        print("time last5:", t.values[-5:])
    ds.close()
elif libs["scipy"]:
    from scipy.io import netcdf_file
    ds = netcdf_file(p, "r", mmap=False)
    print("\n=== via scipy ===")
    print("dimensions:", {k: len(v) for k,v in ds.dimensions.items()})
    print("variables:", list(ds.variables.keys()))
    for vn, v in ds.variables.items():
        print(f"  - {vn}: shape={v.shape} dtype={v.data.dtype} attrs={ {a: getattr(v,a) for a in v.ncattrs()} }")
    if b"time" in ds.variables or "time" in ds.variables:
        tv = ds.variables["time"]
        show_time(tv.data.copy(), getattr(tv,"units",None), getattr(tv,"calendar",None))
    ds.close()
elif libs["h5py"]:
    import h5py
    print("\n=== via h5py (HDF5/netCDF4) ===")
    with h5py.File(p, "r") as f:
        def visit(name, obj):
            print(" ", name, getattr(obj, "shape", ""), getattr(obj, "dtype", ""))
        f.visititems(visit)
else:
    print("\nNo netcdf-capable library installed.")
