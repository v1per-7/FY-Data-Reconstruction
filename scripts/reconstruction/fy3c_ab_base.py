"""Inputs, destination, shared conventions for 2014-19 A and B1/B2."""
from pathlib import Path
import numpy as np
import csv,json,sys
from datetime import date,timedelta

from fy3c.calendar import START,dates,audit,years,months,archive,read_calendar
from fy3c.paths import ROOT, OUT, A, B, FIG
from fy3c.io import js, csvout

for p in [A,B,FIG]:
    p.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT/'scripts/preprocessing'))
listing,avail=read_calendar()
shape=(586,1383)
def grid():
    import h5py
    from fy3c_native_grid import grid_from_attrs
    with h5py.File(listing[np.flatnonzero(avail&(years==2016))[0]]['path']) as f:
        return grid_from_attrs(dict(f.attrs),shape)
