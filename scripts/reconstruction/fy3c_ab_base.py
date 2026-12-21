"""Inputs, destination, shared conventions for 2014-19 A and B1/B2."""
from pathlib import Path
import numpy as np
import csv,json,sys
from datetime import date,timedelta

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/experiments/fy3c_AB_20261214_v1'
A=OUT/'details/A'
B=OUT/'details/B'
FIG=OUT/'figures'
for p in [A,B,FIG]:
    p.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT/'scripts/preprocessing'))
START=date(2014,1,1)
dates=[START+timedelta(days=t) for t in range(2191)]
audit=ROOT/'outputs/diagnostics/fy3c_missing_morphology/2014_2019_file_audit_20261214/details/daily.csv'
with audit.open(encoding='utf-8-sig') as f:
    listing=list(csv.DictReader(f))
assert [d.isoformat() for d in dates]==[r['date'] for r in listing]
avail=np.array([r['status']=='readable' for r in listing])
years=np.array([d.year for d in dates])
months=np.array([d.month for d in dates])
shape=(586,1383)
def js(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda a:a.tolist(),allow_nan=False),encoding='utf8')
def csvout(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
def grid():
    import h5py
    from fy3c_native_grid import grid_from_attrs
    with h5py.File(listing[np.flatnonzero(avail&(years==2016))[0]]['path']) as f:
        return grid_from_attrs(dict(f.attrs),shape)
def archive():
    return np.load(A/'raw.npy',mmap_mode='r')
