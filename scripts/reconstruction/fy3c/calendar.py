"""2014–19 FY calendar. Read the local audit only for raw archive operations."""

import csv
from datetime import date, timedelta

import numpy as np

from .paths import ROOT, A

START = date(2014, 1, 1)
dates = [START + timedelta(days=t) for t in range(2191)]
audit = (
    ROOT
    / "outputs/diagnostics/fy3c_missing_morphology/2014_2019_file_audit_20261214/details/daily.csv"
)
years = np.array([d.year for d in dates])
months = np.array([d.month for d in dates])


def read_calendar(path=audit):
    with path.open(encoding="utf-8-sig") as f:
        listing = list(csv.DictReader(f))
    if [d.isoformat() for d in dates] != [r["date"] for r in listing]:
        raise ValueError(f"FY dates do not match {path}")
    return listing, np.array([r["status"] == "readable" for r in listing])


def archive():
    return np.load(A / "raw.npy", mmap_mode="r")
